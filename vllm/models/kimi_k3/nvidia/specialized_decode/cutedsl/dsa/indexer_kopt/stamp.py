"""Diagnostic globaltimer stamps (DSA_STAMP=1 at compile time; off: no code emitted).

Each device has one int64 buffer of SLOTS min slots and SLOTS max slots; a kernel stamps slot s with
`hi(s)` (atomic max of %globaltimer) or `lo(s)` (atomic min). The buffer address is baked into the kernel at
compile time (the device current during cute.compile). solution/tools/stamps.py reads them."""
import os

import torch
from cutlass import Int64, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import asm

ON = os.environ.get("DSA_STAMP", "0") == "1"
SLOTS = 64
TRACE_CTAS, TRACE_EV = 320, 16  # per-CTA trace region (after the 3 x SLOTS words): [cta, event] int64
_BUF = {}


def buffer(dev_index):
    b = _BUF.get(dev_index)
    if b is None:
        b = torch.zeros(3 * SLOTS + TRACE_CTAS * TRACE_EV, dtype=torch.int64, device=f"cuda:{dev_index}")
        _BUF[dev_index] = b
    return b


def reset(dev_index):
    b = buffer(dev_index)
    b[:SLOTS].fill_(0x7FFFFFFFFFFFFFFF)
    b[SLOTS:].zero_()


def address():
    return buffer(torch.cuda.current_device()).data_ptr()


@asm(Int64)
def now():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@asm()
def _red(pointer, value, op):
    return f"red.relaxed.gpu.global.{op}.u64 [$0], $1;", "l,l,~{memory}", (pointer, Uint64(value))


def lo(slot):
    if ON:
        _red(Int64(address() + 8 * slot), now(), "min")


def hi(slot):
    if ON:
        _red(Int64(address() + 8 * (SLOTS + slot)), now(), "max")


@asm(Int64)
def clock():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm()
def _st(pointer, value):
    return "st.global.u64 [$0], $1;", "l,l,~{memory}", (pointer, Uint64(value))


@asm(Int64)
def now_after(dep):
    """%globaltimer read after `dep` is available."""
    return "{ .reg .b32 t; mov.b32 t, $1; mov.u64 $0, %globaltimer; }", "=l,r", (Uint32(dep),)


@asm(Int64)
def clock_after(dep):
    return "{ .reg .b32 t; mov.b32 t, $1; mov.u64 $0, %clock64; }", "=l,r", (Uint32(dep),)


def mark_after(slot, dep):
    if ON:
        base = Int64(address() + 8 * 2 * SLOTS) + Int64(slot) * 16
        _st(base, now_after(dep))
        _st(base + 8, clock_after(dep))


def mark(slot):
    """Raw (globaltimer, clock64) pair at pair slot `slot` (0..15) of the third region: one CTA's thread only."""
    if ON:
        base = Int64(address() + 8 * 2 * SLOTS) + Int64(slot) * 16
        _st(base, now())
        _st(base + 8, clock())


@asm(Uint32)
def smid():
    return "mov.u32 $0, %smid;", "=r", ()


def cta(event, index, value=None):
    """Per-CTA trace: word [index, event] of the trace region = %globaltimer (or `value`)."""
    if ON:
        base = Int64(address() + 8 * 3 * SLOTS) + (Int64(index) * TRACE_EV + event) * 8
        _st(base, now() if value is None else Int64(value))


def cta_after(event, index, dep):
    if ON:
        base = Int64(address() + 8 * 3 * SLOTS) + (Int64(index) * TRACE_EV + event) * 8
        _st(base, now_after(dep))
