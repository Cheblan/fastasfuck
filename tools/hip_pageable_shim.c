// Workaround for a libamdhip64 7.16 regression on mitsukiyuki (2026-12-03): under Python's heap layout,
// the HIP copy/pointer-query path does a 64-byte-aligned AVX-512 store (vmovdqa64) into a malloc'd
// struct that glibc only aligns to 16, faulting with a general protection fault (kernel log:
// "general protection fault ... libamdhip64.so.7.16.0" at a fixed offset). Forcing malloc to return
// 64-byte-aligned blocks removes the fault. free/realloc/calloc are left to glibc, which frees
// aligned_alloc() pointers natively; this keeps Python startup intact. Only for offline Python evals
// on this one box — NOT part of the engine.
//   gcc -O2 -shared -fPIC -o /tmp/hip_shim.so tools/hip_pageable_shim.c
//   LD_PRELOAD=/tmp/hip_shim.so python3 tools/eval_ht4_kld.py
#include <stddef.h>

void *aligned_alloc(size_t alignment, size_t size);

void *malloc(size_t n) {
    size_t m = (n + 63) & ~(size_t)63;  // round up to a 64-byte multiple (aligned_alloc's requirement)
    return aligned_alloc(64, m ? m : 64);
}
