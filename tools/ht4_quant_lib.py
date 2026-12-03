#!/usr/bin/env python3
"""HT4 (QTIP 16x16 tail-biting Hadamard trellis) quantizer library.

Ported from the validated scratch sim (sim_qwen_v2_recipes / sim_qwen_ht4_screen /
sim_qwen_qtip_ldlq) into the repo. Produces the real packed q/su/sv a kernel consumes, not a
fake-quant BF16. Math invariant (matches kernels/linear_ht4.hpp):
    y = diag(sv) H_128 W_rot H_128 diag(su) x,   W_rot = H_128 diag(sv^-1) W diag(su) H_128
The trellis encoder runs on the GPU via libht_trellis_hip (ht_encode_bits_hip)."""
import ctypes
import math
import os

import numpy as np
import torch


# --------------------------------------------------------------------------- Hadamard + signs
def build_hadamard_128(device, dtype=torch.float32):
    h = torch.ones((1, 1), dtype=torch.float64)
    for _ in range(7):  # 2^7 = 128
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(128.0)
    return h.to(device=device, dtype=dtype)


def rademacher_signs(dim, seed_str, device, dtype=torch.float32):
    import zlib
    seed = zlib.crc32(seed_str.encode("utf-8")) & 0xFFFFFFFF
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int8)
    s = (bits * 2 - 1).to(dtype=dtype)
    return s.to(device)


def hadamard_rotate_in(w, su, h128):
    """W @ diag(su) @ blkdiag(H128) along last dim K (K % 128 == 0)."""
    s = w.shape
    k = s[-1]
    assert k % 128 == 0
    wf = w.float() * su.float()
    return (wf.view(*s[:-1], k // 128, 128) @ h128.float()).view(*s)


def hadamard_inv_in(w_rot, su, h128):
    s = w_rot.shape
    k = s[-1]
    wi = (w_rot.float().view(*s[:-1], k // 128, 128) @ h128.float()).view(*s)
    return wi * su.float()


def hadamard_rotate_out(w, sv, h128):
    """blkdiag(H128) @ diag(sv) @ W along row dim N (N % 128 == 0)."""
    s = w.shape
    n, k = s[-2], s[-1]
    assert n % 128 == 0
    wf = w.float() * sv.float().unsqueeze(-1)
    return torch.matmul(h128.float(), wf.view(*s[:-2], n // 128, 128, k)).view(*s)


def hadamard_inv_out(w_rot, sv, h128):
    s = w_rot.shape
    n, k = s[-2], s[-1]
    wi = torch.matmul(h128.float(), w_rot.float().view(*s[:-2], n // 128, 128, k)).view(*s)
    return wi * sv.float().unsqueeze(-1)


def rotate_hessian_in_cpu(H_cpu_f64, su_dev, h128_dev):
    """H' = R^T H R with R = diag(su) H128, on GPU FP32, returned CPU FP64."""
    k = H_cpu_f64.shape[0]
    nb = k // 128
    suf = su_dev.float()
    hf = h128_dev.float()
    Hs = H_cpu_f64.to(device=h128_dev.device, dtype=torch.float32) * (suf.unsqueeze(1) * suf.unsqueeze(0))
    t = torch.matmul(hf, Hs.view(nb, 128, k)).view(k, nb, 128)
    H_rot = torch.matmul(t, hf).view(k, k)
    return (0.5 * (H_rot + H_rot.T)).cpu().to(torch.float64)


# --------------------------------------------------------------------------- codebook + HIP encoder
def build_codebook():
    """65536-entry FP16 codebook: state16 -> h=state*0x83dcd12d; b=sum_bytes(h); f16((1774*b-905216)/262144)."""
    states = np.arange(65536, dtype=np.uint32)
    h = states * np.uint32(0x83dcd12d)
    b = h.view(np.uint8).reshape(65536, 4).astype(np.int32).sum(axis=1)
    return ((1774 * b - 905216).astype(np.float32) / 262144.0).astype(np.float16).astype(np.float32)


def load_ht4_hip(dev, so_path):
    lib = ctypes.CDLL(so_path)
    lib.ht_hip_preflight.restype = ctypes.c_int
    lib.ht_hip_last_error.restype = ctypes.c_char_p
    lib.ht_encode_bits_hip.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ht_encode_bits_hip.restype = ctypes.c_int
    rc = lib.ht_hip_preflight()
    assert rc == 0, f"ht_hip_preflight failed rc={rc}: {lib.ht_hip_last_error().decode()}"
    cb_np = build_codebook()
    return lib, cb_np, torch.from_numpy(cb_np).to(dev)


# --------------------------------------------------------------------------- packing
def pack_tiles_u8(codes_nb_r_256):
    """Pack per-column-block codes [nb_r, 256] (left 128 = rows0..15 cols0..7 row-major, then right 128)
    into the kernel's [nb_r, 128] byte layout: 32 uint32 words per tile (words 0..15 left rows, 16..31
    right rows), each word = 8 nibbles MSB-first (c0<<28 | ... | c7)."""
    nb_r = codes_nb_r_256.shape[0]
    c = codes_nb_r_256.astype(np.uint32)
    left = c[:, :128].reshape(nb_r, 16, 8)
    right = c[:, 128:].reshape(nb_r, 16, 8)
    shift = np.uint32([28, 24, 20, 16, 12, 8, 4, 0])
    wl = (left << shift).sum(axis=2)   # [nb_r, 16]
    wr = (right << shift).sum(axis=2)
    words = np.concatenate([wl, wr], axis=1)  # [nb_r, 32]
    return words.astype(np.uint32).view(np.uint8).reshape(nb_r, 128)


# --------------------------------------------------------------------------- BlockLDLQ + HT4
def prepare_qtip_U(H_cpu_f64, name, h128, sc, damp=0.01):
    dev = h128.device
    k = H_cpu_f64.shape[0]
    su = rademacher_signs(k, name + ".su", dev)
    H_rot = rotate_hessian_in_cpu(H_cpu_f64, su, h128)
    U = sc.compute_hinv_chol_cpu(H_rot, damp=damp).to(device=dev, dtype=torch.float32)
    return su, U


def quant_ht4(w, H_cpu_f64, name, h128, ht_lib, cb_np, cb_dev, beam=128, damp=0.01, precomp_U=None):
    """Block-16 LDLQ + HT4 trellis. Returns (q_u8 [N/16, K/16, 128], su [K], sv [N])."""
    n, k = w.shape
    assert n % 128 == 0 and k % 128 == 0, f"{name}: N={n} K={k} must be multiples of 128"
    dev = w.device
    if precomp_U is not None:
        su, U = precomp_U
    else:
        import sim_qwen_calib as sc
        su, U = prepare_qtip_U(H_cpu_f64, name, h128, sc, damp=damp)

    wf = w.float()
    sign_v = rademacher_signs(n, name + ".sv", dev)
    rms = wf.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)
    sv = sign_v * rms
    w_norm = (wf / sv.unsqueeze(-1)) * su
    ones_k = torch.ones_like(su)
    ones_n = torch.ones((n,), device=dev, dtype=torch.float32)
    W_work = hadamard_rotate_out(hadamard_rotate_in(w_norm, ones_k, h128), ones_n, h128)

    nb_r = n // 16
    q_blocks = []
    for c0 in range(0, k, 16):
        c1 = c0 + 16
        W_blk = W_work[:, c0:c1]
        wt = W_blk.view(nb_r, 16, 16)
        tiles_t = torch.cat([wt[..., :8].reshape(nb_r, 128), wt[..., 8:].reshape(nb_r, 128)], dim=1).contiguous()
        tiles_np = tiles_t.cpu().numpy().astype(np.float32)
        codes_np = np.empty((nb_r, 256), dtype=np.uint8)
        rc = ht_lib.ht_encode_bits_hip(tiles_np.ctypes.data, cb_np.ctypes.data, codes_np.ctypes.data, nb_r, beam, 4)
        assert rc == 0, f"ht_encode_bits_hip failed {name} c0={c0}: rc={rc}"
        q_blocks.append(pack_tiles_u8(codes_np))  # [nb_r, 128] bytes

        codes_dev = torch.from_numpy(codes_np).to(device=dev, dtype=torch.int32)
        # Tail-biting cyclic decode: the 16-bit state at position t is the last 4 codes (the trellis history
        # is 16 bits = 4 symbols), wrapping at the 256-symbol cycle end.
        cp = torch.cat([codes_dev[:, -3:], codes_dev], dim=1)  # [nb_r, 259]
        win = cp.unfold(1, 4, 1)  # [nb_r, 256, 4] = codes[t-3..t]
        st_all = (win[..., 0] << 12) | (win[..., 1] << 8) | (win[..., 2] << 4) | win[..., 3]
        rec = cb_dev[st_all]  # [nb_r, 256]
        Q_blk = torch.cat([rec[:, :128].view(nb_r, 16, 8), rec[:, 128:].view(nb_r, 16, 8)], dim=2).reshape(n, 16)
        if c1 < k:
            E_blk = W_blk - Q_blk
            U_00 = U[c0:c1, c0:c1]
            Err_s = torch.linalg.solve_triangular(U_00.T, E_blk.T, upper=False).T
            W_work[:, c1:] -= Err_s @ U[c0:c1, c1:]

    q = np.stack(q_blocks, axis=1).reshape(nb_r, k // 16, 128)  # [N/16, K/16, 128]
    return q, su.detach().cpu().numpy(), sv.detach().cpu().numpy()


def dequant_ht4(q_u8, su, sv, h128, cb_np):
    """Pack-side inverse: q [N/16,K/16,128] u8 + su/sv -> effective weight W' [N,K] (torch, GPU ok).
    W' = diag(sv) blkH Q_rot blkH diag(su) - exactly what the HT4 kernel computes per output row."""
    dev = h128.device
    nb_r, nb_c = q_u8.shape[0], q_u8.shape[1]
    n, k = nb_r * 16, nb_c * 16
    words = torch.from_numpy(np.ascontiguousarray(q_u8)).to(dev).view(torch.uint32).to(torch.int32)  # [nb_r, nb_c, 32]
    n32 = torch.arange(8, device=dev, dtype=torch.int32)
    nib = ((words.unsqueeze(-1) >> ((7 - n32) * 4)) & 0xF)  # [nb_r, nb_c, 32, 8]
    codes = torch.empty((nb_r, nb_c, 256), device=dev, dtype=torch.int32)
    codes[:, :, 0:128] = nib[:, :, 0:16, :].reshape(nb_r, nb_c, 128).to(torch.int32)    # left rows 0..15
    codes[:, :, 128:256] = nib[:, :, 16:32, :].reshape(nb_r, nb_c, 128).to(torch.int32)  # right rows
    cp = torch.cat([codes[:, :, -3:], codes], dim=2)
    win = cp.unfold(2, 4, 1)  # [nb_r, nb_c, 256, 4]
    st = (win[..., 0] << 12) | (win[..., 1] << 8) | (win[..., 2] << 4) | win[..., 3]
    cb_dev = torch.from_numpy(cb_np).to(dev)
    rec = cb_dev[st]  # [nb_r, nb_c, 256]
    left = rec[:, :, 0:128].reshape(nb_r, nb_c, 16, 8)
    right = rec[:, :, 128:256].reshape(nb_r, nb_c, 16, 8)
    tile = torch.cat([left, right], dim=3)  # [nb_r, nb_c, 16, 16]
    Q_rot = tile.permute(0, 2, 1, 3).reshape(n, k)  # [N, K]
    suf = torch.from_numpy(np.ascontiguousarray(su)).to(dev)
    svf = torch.from_numpy(np.ascontiguousarray(sv)).to(dev)
    ones_k, ones_n = torch.ones_like(suf), torch.ones(n, device=dev)
    w_un = hadamard_inv_in(hadamard_inv_out(Q_rot, ones_n, h128), ones_k, h128)
    return (w_un * svf.unsqueeze(-1)) * suf
