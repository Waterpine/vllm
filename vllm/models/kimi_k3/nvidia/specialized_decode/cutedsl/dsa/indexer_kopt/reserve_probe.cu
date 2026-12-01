// Untimed, separate-process SM/GPC topology probe. All members of a cluster
// reside in one GPC. Union the observed memberships across repeated launches.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>
#define CK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); return 1; } } while (0)
__global__ void probe(int* out, int spin) {
  unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  if (threadIdx.x == 0) out[blockIdx.x] = sm;
  auto start = clock64(); while (clock64() - start < spin) {}
}
int main(int argc, char** argv) {
  CK(cudaSetDevice(argc > 1 ? atoi(argv[1]) : 0));
  CK(cudaFuncSetAttribute(probe, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  CK(cudaFuncSetAttribute(probe, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024));
  std::vector<int> parent(1024); for (int i=0; i<1024; ++i) parent[i]=i;
  auto find = [&](int x) { while (parent[x]!=x) x=parent[x]=parent[parent[x]]; return x; };
  std::set<int> seen;
  for (int cs : {16, 10, 8, 5, 3, 4}) {
    cudaLaunchAttribute attr{}; attr.id=cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x=cs; attr.val.clusterDim.y=1; attr.val.clusterDim.z=1;
    cudaLaunchConfig_t cfg{}; cfg.attrs=&attr; cfg.numAttrs=1;
    cfg.blockDim=dim3(32); cfg.gridDim=dim3(cs); cfg.dynamicSmemBytes=200*1024;
    int maxc=0; CK(cudaOccupancyMaxActiveClusters(&maxc, probe, &cfg));
    int nb=maxc*cs; cfg.gridDim=dim3(nb);
    int* d; CK(cudaMalloc(&d, nb*sizeof(int)));
    std::vector<int> h(nb);
    for (int rep=0; rep<50; ++rep) {
      CK(cudaLaunchKernelEx(&cfg, probe, d, 200000+rep*1000));
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), d, nb*sizeof(int), cudaMemcpyDeviceToHost));
      for (int s : h) { if (s<0 || s>=1024) return 2; seen.insert(s); }
      for (int c=0; c<maxc; ++c) for (int k=1; k<cs; ++k) {
        int a=find(h[c*cs]), b=find(h[c*cs+k]); if (a!=b) parent[a]=b;
      }
    }
    CK(cudaFree(d));
  }
  std::map<int,std::vector<int>> groups;
  for (int s : seen) groups[find(s)].push_back(s);
  int sms=0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, argc > 1 ? atoi(argv[1]) : 0));
  printf("{\"sms\":%d,\"groups\":[", sms); bool first=true;
  for (const auto& kv : groups) {
    if (!first) printf(","); first=false; printf("[");
    for (size_t i=0; i<kv.second.size(); ++i) printf("%s%d", i ? "," : "", kv.second[i]);
    printf("]");
  }
  printf("]}\n");
}
