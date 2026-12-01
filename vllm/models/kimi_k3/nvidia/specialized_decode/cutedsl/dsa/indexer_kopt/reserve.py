"""Reserve three GPCs for MlaQuery while short/medium rows are scored.

One uint32 at the end of the oversized logits scratch holds two 16-bit ticket
counters. Preferred-SM CTAs count up from 0, reserved-SM CTAs count down from
ctas - 1. For P preferred and R reserved arrivals (P + R = ctas), the ticket
sets are [0, P) and [ctas - R, ctas): every ticket occurs exactly once even if
an idle CTA exits and its SM receives another CTA. Tickets below workers
partition all score tiles; the others exit before touching predecessor data.

The selector resets this word AFTER its original PDL wait: every scorer CTA
has then obtained its ticket and either exited or triggered at its end.
The next invocation on the same stream cannot get ahead of that reset.
There are no new polls, synchronization kernels, or changes to exchange epochs.
The topology probe runs in a separate process during prepare, so its CUDA
module does not remain loaded in the inference process.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm

GPCS = int(os.environ.get("DSA_RESERVE_GPCS", "3"))
assert 0 <= GPCS <= 7
# SMs reserved per chosen GPC (MlaQuery: two 8-CTA clusters per GPC need 16; the rest stay scorer workers) and the
# most tiles per worker on calls that reserve (wider rows: the whole-grid schedule).
PER_GPC = int(os.environ.get("DSA_RESERVE_PER_GPC", "16"))
TILES = int(os.environ.get("DSA_RESERVE_TILES", "3"))
assert 8 <= PER_GPC <= 20 and TILES >= 1


@functools.cache
def topology(device):
    """kopt integration: the probe binary ships prebuilt next to this module (kopt_bin/, built in the f4c9618
    devtools image); else it is built with nvcc into the temp dir. Any failure keeps the ordinary scorer schedule
    (no reservation: same bits, only the CTA placement differs)."""
    import tempfile

    source = Path(__file__).with_name("reserve_probe.cu")
    name = "reserve-probe-" + hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    path = Path(__file__).with_name("kopt_bin") / name
    try:
        if not path.exists():
            path = Path(tempfile.gettempdir()) / name
            if not path.exists():
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                subprocess.run(["nvcc", "-O2", "-arch=sm_103a", str(source), "-o", str(tmp)], check=True)
                os.replace(tmp, path)
        result = json.loads(subprocess.check_output([str(path.resolve()), str(device)], text=True, timeout=120))
    except Exception as error:  # noqa: BLE001
        print(f"=== kopt-indexer: GPC probe failed on device {device} ({type(error).__name__}: {error}); "
              "no GPC reservation", flush=True)
        return (), 0
    groups = result["groups"]
    # Only selected groups need complete coverage. Unobserved SMs stay preferred.
    chosen = sorted(groups, key=lambda g: (-len(g), min(g)))[:GPCS]
    if len(chosen) != GPCS or any(len(g) != 20 for g in chosen):
        return (), 0  # Unrecognized topology: retain the ordinary scorer schedule.
    bits = [0] * 8
    count = 0
    for group in chosen:
        for sm in sorted(group)[:PER_GPC]:
            if sm >= 256:
                raise RuntimeError(f"SM ID exceeds bitmap: {sm}")
            bits[sm // 32] |= 1 << (sm % 32)
            count += 1
    return tuple(bits), count


@asm(Uint32)
def smid():
    return "mov.u32 $0, %smid;", "=r", ()


@asm(Int32)
def ticket(pointer, reserved, ctas):
    code = ("{ .reg .pred p; .reg .u32 v, inc, high, low; "
            "setp.ne.u32 p, $2, 0; selp.u32 inc, 65536, 1, p; "
            "atom.relaxed.gpu.global.add.u32 v, [$1], inc; "
            "shr.u32 high, v, 16; sub.u32 high, $3, high; sub.u32 high, high, 1; "
            "and.b32 low, v, 65535; selp.u32 $0, high, low, p; }")
    return code, "=r,l,r,r,~{memory}", (pointer, Uint32(reserved), Int32(ctas))


@asm()
def exit_idle(index, workers):
    return ("{ .reg .pred p; setp.ge.s32 p, $0, $1; @p exit; }", "r,r,~{memory}",
            (Int32(index), Int32(workers)))


@asm()
def reset_word(pointer):
    return "st.relaxed.gpu.global.u32 [$0], 0;", "l,~{memory}", (pointer,)


def counter(logits):
    return logits.iterator.toint() + Int64(cute.size(logits) * 2 - 4)


@cute.jit
def reset(logits, tid, row):
    if tid == 0 and row == 0:
        reset_word(counter(logits))
