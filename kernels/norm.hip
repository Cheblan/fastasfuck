#include "kernels/norm.hpp"

#include "common/hip_check.hpp"
#include "kernels/device_info.hpp"
#include "kernels/math_utils.hpp"

#include <cmath>
#include <cstdint>

namespace faf::kernels {

namespace {

constexpr int kThreads = 256;           // one block per row; LDS tree reduction, no wave-size assumption
constexpr int64_t kMaxRowLen = 1 << 20; // far above any real norm width; catches a rows/d mix-up
constexpr int64_t kMaxRows = 0x7fffffff;
constexpr int64_t kMaxGroups = 64;      // qwen4_exp has 4; catches a groups/d or tokens/groups mix-up

// Round through the activation dtype (identity for F32).
template <typename T> __device__ inline float round_act(float v) { return as_stored<T>(v); }

// 1 / sqrt(mean(x^2) + eps) for this block's row; all threads get the result.
template <typename T>
__device__ inline float row_inv_rms(const T *xr, int64_t d, float eps, float *red) {
    float ss = 0.f;
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
        float v = load(xr, j);
        ss += v * v;
    }
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    // 1/sqrtf rather than rsqrtf: sqrtf/division are correctly rounded by default in HIP,
    // rsqrtf is an approximation.
    return 1.0f / sqrtf(red[0] / (float)d + eps);
}

// One block per d-wide row. Row r uses weight slice r % groups (groups = 1: plain rmsnorm_zc; grouped: the rows
// are a [tokens, groups * d] tensor's slices, so consecutive rows walk the groups).
template <typename T>
__global__ void __launch_bounds__(kThreads)
    rmsnorm_zc_kernel(const T *x, const float *w, T *out, int64_t d, int groups, float eps) {
    __shared__ float red[kThreads];
    const T *xr = x + (int64_t)blockIdx.x * d;
    T *orow = out + (int64_t)blockIdx.x * d;
    const float *wr = w + (int64_t)(blockIdx.x % (unsigned)groups) * d;
    float inv = row_inv_rms(xr, d, eps, red);
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) store(orow, j, (load(xr, j) * inv) * (1.0f + wr[j]));
}

void launch_rmsnorm_zc(const char *op, const void *x, const float *w, void *out, int64_t rows, int64_t d, int groups,
                       float eps, Act act, hipStream_t stream) {
    dim3 grid((unsigned)rows), block(kThreads);
    switch (act) {
        case Act::F32:
            rmsnorm_zc_kernel<float><<<grid, block, 0, stream>>>(static_cast<const float *>(x), w,
                                                                 static_cast<float *>(out), d, groups, eps);
            break;
        case Act::BF16:
            rmsnorm_zc_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x), w,
                                                                    static_cast<uint16_t *>(out), d, groups, eps);
            break;
        default: FAF_FAIL(op, ": unsupported activation dtype ", (int)act);
    }
}

template <typename T>
__global__ void __launch_bounds__(kThreads)
    rmsnorm_gated_kernel(const T *x, const T *z, const float *w, T *out, int64_t d, float eps, int64_t z_heads,
                         int64_t z_ts) {
    __shared__ float red[kThreads];
    int64_t base = (int64_t)blockIdx.x * d;
    const int64_t zbase = z_heads > 0 ? (int64_t)blockIdx.x / z_heads * z_ts + (int64_t)blockIdx.x % z_heads * d : base;
    float inv = row_inv_rms(x + base, d, eps, red);
    for (int64_t j = threadIdx.x; j < d; j += blockDim.x) {
        float n = round_act<T>(load(x, base + j) * inv);  // reference casts the normed value back first
        float zv = load(z, zbase + j);
        store(out, base + j, (w[j] * n) * (1.0f / (1.0f + expf(-zv))));
    }
}

// The GDN gate norm's shape (BF16, d = 128): a wave per row, kGatedRows rows a block, lane l holding elements
// 4l .. 4l + 3 (one 8-byte load of x and of z, one 8-byte store). The block-per-row kernel above leaves half its 256
// threads idle on a 128-wide row.
// Bit-identical to it: the square sum follows that kernel's LDS tree order for d = 128 exactly (its threads 128..255
// add zeros; then s = 64, 32, .., 1), here as P[i] = sq[i] + sq[i + 64] (lane l + 16), P[i] + P[i + 32] (lane l + 8),
// then + 16, + 8, + 4 (lanes l + 4, + 2, + 1) and + 2, + 1 inside the lane. The squares use __fmul_rn so the compiler
// can't fuse a square into the next add (the tree adds already-rounded squares; a BF16 value's square is exact in
// FP32, so this only matters if the input type ever widens). Wave32 (gfx11) is checked on the host.
constexpr int kGatedD = 128, kGatedRows = 8;

__device__ inline float4 shfl_down4(float4 v, int s) {
    return make_float4(__shfl_down(v.x, s, 32), __shfl_down(v.y, s, 32), __shfl_down(v.z, s, 32),
                       __shfl_down(v.w, s, 32));
}
__device__ inline float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

__global__ void __launch_bounds__(kGatedRows * 32)
    rmsnorm_gated_d128_kernel(const uint16_t *x, const uint16_t *z, const float *w, uint16_t *out, int64_t rows,
                              float eps, int64_t z_heads, int64_t z_ts) {
    const int lane = (int)threadIdx.x % 32;
    const int64_t row = (int64_t)blockIdx.x * kGatedRows + threadIdx.x / 32;
    if (row >= rows) return;  // wave-uniform
    const int64_t base = row * kGatedD + 4 * lane;
    const int64_t zbase = (z_heads > 0 ? row / z_heads * z_ts + row % z_heads * kGatedD : row * kGatedD) + 4 * lane;
    const uint2 xb = *reinterpret_cast<const uint2 *>(x + base), zb = *reinterpret_cast<const uint2 *>(z + zbase);
    const float xv[4] = {__uint_as_float(xb.x << 16), __uint_as_float(xb.x & 0xffff0000u),
                         __uint_as_float(xb.y << 16), __uint_as_float(xb.y & 0xffff0000u)};
    float4 p = make_float4(__fmul_rn(xv[0], xv[0]), __fmul_rn(xv[1], xv[1]), __fmul_rn(xv[2], xv[2]),
                           __fmul_rn(xv[3], xv[3]));
    p = add4(p, shfl_down4(p, 16));  // i + 64: valid in lanes 0..15
    p = add4(p, shfl_down4(p, 8));   // i + 32: lanes 0..7
    p = add4(p, shfl_down4(p, 4));   // i + 16: lanes 0..3
    p = add4(p, shfl_down4(p, 2));   // i + 8: lanes 0..1
    p = add4(p, shfl_down4(p, 1));   // i + 4: lane 0
    const float s2x = p.x + p.z, s2y = p.y + p.w;  // i + 2
    const float total = __shfl(s2x + s2y, 0, 32);  // i + 1, broadcast
    const float inv = 1.0f / sqrtf(total / (float)kGatedD + eps);
    const float4 wv = *reinterpret_cast<const float4 *>(w + 4 * lane);
    const float ww[4] = {wv.x, wv.y, wv.z, wv.w};
    const float zv[4] = {__uint_as_float(zb.x << 16), __uint_as_float(zb.x & 0xffff0000u),
                         __uint_as_float(zb.y << 16), __uint_as_float(zb.y & 0xffff0000u)};
    uint16_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {  // the same per-element expression as rmsnorm_gated_kernel
        const float n = round_act<uint16_t>(xv[i] * inv);
        o[i] = f32_to_bf16_bits((ww[i] * n) * (1.0f / (1.0f + expf(-zv[i]))));
    }
    *reinterpret_cast<uint2 *>(out + base) =
        make_uint2((uint32_t)o[0] | ((uint32_t)o[1] << 16), (uint32_t)o[2] | ((uint32_t)o[3] << 16));
}

// The d128 kernel's preconditions; anything else runs rmsnorm_gated_kernel.
bool gated_d128_fits(const void *x, const void *z, const float *w, const void *out, int64_t d, Act act, int64_t z_heads,
                     int64_t z_ts) {
    auto a = [](const void *p, uintptr_t n) { return reinterpret_cast<uintptr_t>(p) % n == 0; };
    return act == Act::BF16 && d == kGatedD && a(x, 8) && a(z, 8) && a(out, 8) && a(w, 16) &&
           (z_heads == 0 || z_ts % 4 == 0);
}

void check_common(const char *op, const void *x, const float *w, const void *out, int64_t rows, int64_t d, float eps) {
    FAF_CHECK(x != nullptr && w != nullptr && out != nullptr, op, ": null pointer (x=", x, ", w=", w, ", out=", out,
                ")");
    FAF_CHECK(rows >= 1 && rows <= kMaxRows, op, ": rows = ", rows, ", expected 1..", kMaxRows);
    FAF_CHECK(d >= 1 && d <= kMaxRowLen, op, ": d = ", d, ", expected 1..", kMaxRowLen);
    FAF_CHECK(std::isfinite(eps) && eps > 0.f, op, ": eps must be finite and > 0, got ", eps);
}

}  // namespace

void rmsnorm_zc(const void *x, const float *w, void *out, int64_t rows, int64_t d, float eps, Act act,
                hipStream_t stream) {
    check_common("rmsnorm_zc", x, w, out, rows, d, eps);
    launch_rmsnorm_zc("rmsnorm_zc", x, w, out, rows, d, 1, eps, act, stream);
    FAF_HIP_CHECK_LAUNCH("rmsnorm_zc ", act_name(act), " rows=", rows, " d=", d);
}

void group_rmsnorm_zc(const void *x, const float *w, void *out, int64_t tokens, int64_t groups, int64_t d, float eps,
                      Act act, hipStream_t stream) {
    FAF_CHECK(groups >= 1 && groups <= kMaxGroups, "group_rmsnorm_zc: groups = ", groups, ", expected 1..",
                kMaxGroups);
    FAF_CHECK(tokens >= 1 && tokens <= kMaxRows / groups, "group_rmsnorm_zc: tokens = ", tokens, ", expected 1..",
                kMaxRows / groups, " (tokens * groups = rows must fit the grid)");
    // rows/d/eps/pointers: the same limits as rmsnorm_zc, on the [tokens * groups, d] view.
    check_common("group_rmsnorm_zc", x, w, out, tokens * groups, d, eps);
    launch_rmsnorm_zc("group_rmsnorm_zc", x, w, out, tokens * groups, d, (int)groups, eps, act, stream);
    FAF_HIP_CHECK_LAUNCH("group_rmsnorm_zc ", act_name(act), " tokens=", tokens, " groups=", groups, " d=", d);
}

void rmsnorm_gated(const void *x, const void *z, const float *w, void *out, int64_t rows, int64_t d, float eps,
                   GateAct gate, Act act, hipStream_t stream, int64_t z_heads, int64_t z_token_stride) {
    check_common("rmsnorm_gated", x, w, out, rows, d, eps);
    FAF_CHECK(z != nullptr, "rmsnorm_gated: gate z is null");
    FAF_CHECK(z_heads >= 0 && (z_heads == 0 || (rows % z_heads == 0 && z_token_stride >= z_heads * d)),
                "rmsnorm_gated: z layout z_heads = ", z_heads, ", z_token_stride = ", z_token_stride, " for rows = ", rows,
                ", d = ", d, " (expected z_heads 0, or dividing rows with a token stride >= z_heads * d)");
    FAF_CHECK(gate == GateAct::Sigmoid, "rmsnorm_gated: unknown gate activation ", (int)gate);
    if (gated_d128_fits(x, z, w, out, d, act, z_heads, z_token_stride)) {
        FAF_CHECK(device_warp_size(kGatedRows * 32) == 32, "rmsnorm_gated: the d128 kernel needs wave32, the device "
                    "runs wave", device_warp_size(kGatedRows * 32));
        dim3 grid((unsigned)((rows + kGatedRows - 1) / kGatedRows)), block(kGatedRows * 32);
        rmsnorm_gated_d128_kernel<<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x),
                                                              static_cast<const uint16_t *>(z), w,
                                                              static_cast<uint16_t *>(out), rows, eps, z_heads,
                                                              z_token_stride);
        FAF_HIP_CHECK_LAUNCH("rmsnorm_gated d128 sigmoid rows=", rows);
        return;
    }
    dim3 grid((unsigned)rows), block(kThreads);
    switch (act) {
        case Act::F32:
            rmsnorm_gated_kernel<float><<<grid, block, 0, stream>>>(
                static_cast<const float *>(x), static_cast<const float *>(z), w, static_cast<float *>(out), d, eps,
                z_heads, z_token_stride);
            break;
        case Act::BF16:
            rmsnorm_gated_kernel<uint16_t><<<grid, block, 0, stream>>>(static_cast<const uint16_t *>(x),
                                                                       static_cast<const uint16_t *>(z), w,
                                                                       static_cast<uint16_t *>(out), d, eps,
                                                                       z_heads, z_token_stride);
            break;
        default: FAF_FAIL("rmsnorm_gated: unsupported activation dtype ", (int)act);
    }
    FAF_HIP_CHECK_LAUNCH("rmsnorm_gated sigmoid ", act_name(act), " rows=", rows, " d=", d);
}

namespace {

__device__ __forceinline__ float wave32_sum_norm(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}

__device__ __forceinline__ float block_sum_256_norm(float v, float *smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = wave32_sum_norm(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tot = wave32_sum_norm(tot);
    if (threadIdx.x == 0) smem[0] = tot;
    __syncthreads();
    return smem[0];
}

template <typename T>
__launch_bounds__(256) __global__
void rmsnorm_standard_kernel(const T *__restrict__ x, const float *__restrict__ w, T *__restrict__ out, int64_t rows,
                             int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    float sq_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = load(x, r * D + d);
        sq_sum += v * v;
    }
    const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        store(out, r * D + d, load(x, r * D + d) * inv * w[d]);
    }
}

template <typename Tin, typename Tout>
__launch_bounds__(256) __global__
void layernorm_kernel(const Tin *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
                      Tout *__restrict__ out, int64_t T_len, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T_len) return;

    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) sum += load(x, t * D + d);
    const float mean = block_sum_256_norm(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float df = load(x, t * D + d) - mean;
        var_sum += df * df;
    }
    const float inv = rsqrtf(block_sum_256_norm(var_sum, smem) / static_cast<float>(D) + eps);

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float norm = (load(x, t * D + d) - mean) * inv;
        store(out, t * D + d, norm * w[d] + b[d]);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void rmsnorm_pair_concat_kernel(const T *__restrict__ a, const float *__restrict__ wa, const T *__restrict__ b,
                                const float *__restrict__ wb, T *__restrict__ out, int64_t rows, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    if (r >= rows) return;
    const T *src = (blockIdx.x == 0) ? (a + r * D) : (b + r * D);
    const float *w = (blockIdx.x == 0) ? wa : wb;
    T *dst = out + r * (2 * D) + ((blockIdx.x == 0) ? 0 : D);
    float sq_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = load(src, d);
        sq_sum += v * v;
    }
    const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        store(dst, d, load(src, d) * inv * w[d]);
    }
}

template <typename T>
__launch_bounds__(256) __global__
void rmsnorm_dual_kernel(const T *__restrict__ x, const float *__restrict__ w1, const float *__restrict__ w2,
                         T *__restrict__ out1, T *__restrict__ out2, int64_t rows, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const T *xr = x + r * D;
    T *o1 = out1 + r * D;
    T *o2 = out2 + r * D;
    if (D <= 4096) {
        float v_buf[16];
        float sq_sum = 0.0f;
        int n = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = load(xr, d);
            v_buf[n++] = v;
            sq_sum += v * v;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        int idx = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float vn = v_buf[idx++] * inv;
            store(o1, d, vn * w1[d]);
            store(o2, d, vn * w2[d]);
        }
    } else {
        float sq_sum = 0.0f;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float v = load(xr, d);
            sq_sum += v * v;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float vn = load(xr, d) * inv;
            store(o1, d, vn * w1[d]);
            store(o2, d, vn * w2[d]);
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void residual_add_rmsnorm_inplace_kernel(T *__restrict__ x, const T *__restrict__ y, const float *__restrict__ w,
                                         T *__restrict__ norm_out, int64_t rows, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    T *xr = x + r * D;
    const T *yr = y + r * D;
    T *nr = norm_out + r * D;
    if (D <= 4096) {
        float s_buf[16];
        float sq_sum = 0.0f;
        int n = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float s = as_stored<T>(load(xr, d) + load(yr, d));
            store(xr, d, s);
            s_buf[n++] = s;
            sq_sum += s * s;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        int idx = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            store(nr, d, s_buf[idx++] * inv * w[d]);
        }
    } else {
        float sq_sum = 0.0f;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float s = as_stored<T>(load(xr, d) + load(yr, d));
            store(xr, d, s);
            sq_sum += s * s;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            store(nr, d, load(xr, d) * inv * w[d]);
        }
    }
}

template <typename T>
__launch_bounds__(256) __global__
void residual_add3_rmsnorm_dup_kernel(const T *__restrict__ a, const T *__restrict__ b, const T *__restrict__ c,
                                      const float *__restrict__ w, T *__restrict__ out1, T *__restrict__ out2,
                                      int64_t rows, int64_t D, float eps) {
    __shared__ float smem[8];
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const T *ar = a + r * D;
    const T *br = b + r * D;
    const T *cr = c + r * D;
    T *o1 = out1 + r * D;
    T *o2 = out2 ? (out2 + r * D) : nullptr;
    if (D <= 4096) {
        float s_buf[16];
        float sq_sum = 0.0f;
        int n = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float tmp = as_stored<T>(load(ar, d) + load(br, d));
            const float sum = as_stored<T>(load(cr, d) + tmp);
            s_buf[n++] = sum;
            sq_sum += sum * sum;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        int idx = 0;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float val = as_stored<T>(s_buf[idx++] * inv * w[d]);
            store(o1, d, val);
            if (o2 != nullptr) store(o2, d, val);
        }
    } else {
        float sq_sum = 0.0f;
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float tmp = as_stored<T>(load(ar, d) + load(br, d));
            const float sum = as_stored<T>(load(cr, d) + tmp);
            sq_sum += sum * sum;
        }
        const float inv = rsqrtf(block_sum_256_norm(sq_sum, smem) / static_cast<float>(D) + eps);
        for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
            const float tmp = as_stored<T>(load(ar, d) + load(br, d));
            const float sum = as_stored<T>(load(cr, d) + tmp);
            const float val = as_stored<T>(sum * inv * w[d]);
            store(o1, d, val);
            if (o2 != nullptr) store(o2, d, val);
        }
    }
}

}  // namespace

void rmsnorm_standard(const void *x, const float *w, void *out, int64_t rows, int64_t D, float eps, Act act,
                      hipStream_t stream) {
    if (rows <= 0) return;
    if (act == Act::BF16) {
        hipLaunchKernelGGL(rmsnorm_standard_kernel<uint16_t>, dim3((unsigned)rows), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, static_cast<uint16_t *>(out), rows, D, eps);
    } else {
        hipLaunchKernelGGL(rmsnorm_standard_kernel<float>, dim3((unsigned)rows), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, static_cast<float *>(out), rows, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "rmsnorm_standard launch");
}

void rmsnorm_pair_concat(const void *a, const float *wa, const void *b, const float *wb, void *out, int64_t rows,
                         int64_t D, float eps, Act act, hipStream_t stream) {
    if (rows <= 0) return;
    const dim3 grid(2, static_cast<unsigned>(rows));
    if (act == Act::BF16) {
        hipLaunchKernelGGL(rmsnorm_pair_concat_kernel<uint16_t>, grid, dim3(256), 0, stream,
                           static_cast<const uint16_t *>(a), wa, static_cast<const uint16_t *>(b), wb,
                           static_cast<uint16_t *>(out), rows, D, eps);
    } else {
        hipLaunchKernelGGL(rmsnorm_pair_concat_kernel<float>, grid, dim3(256), 0, stream,
                           static_cast<const float *>(a), wa, static_cast<const float *>(b), wb,
                           static_cast<float *>(out), rows, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "rmsnorm_pair_concat launch");
}

void rmsnorm_dual(const void *x, const float *w1, const float *w2, void *out1, void *out2, int64_t rows, int64_t D,
                  float eps, Act act, hipStream_t stream) {
    if (rows <= 0) return;
    if (act == Act::BF16) {
        hipLaunchKernelGGL(rmsnorm_dual_kernel<uint16_t>, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w1, w2, static_cast<uint16_t *>(out1),
                           static_cast<uint16_t *>(out2), rows, D, eps);
    } else {
        hipLaunchKernelGGL(rmsnorm_dual_kernel<float>, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                           static_cast<const float *>(x), w1, w2, static_cast<float *>(out1),
                           static_cast<float *>(out2), rows, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "rmsnorm_dual launch");
}

void residual_add_rmsnorm_inplace(void *x, const void *y, const float *w, void *norm_out, int64_t rows, int64_t D,
                                  float eps, Act act, hipStream_t stream) {
    if (rows <= 0) return;
    if (act == Act::BF16) {
        hipLaunchKernelGGL(residual_add_rmsnorm_inplace_kernel<uint16_t>, dim3(static_cast<unsigned>(rows)), dim3(256),
                           0, stream, static_cast<uint16_t *>(x), static_cast<const uint16_t *>(y), w,
                           static_cast<uint16_t *>(norm_out), rows, D, eps);
    } else {
        hipLaunchKernelGGL(residual_add_rmsnorm_inplace_kernel<float>, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
                           stream, static_cast<float *>(x), static_cast<const float *>(y), w,
                           static_cast<float *>(norm_out), rows, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "residual_add_rmsnorm_inplace launch");
}

void residual_add3_rmsnorm_dup(const void *a, const void *b, const void *c, const float *w, void *out1, void *out2,
                               int64_t rows, int64_t D, float eps, Act act, hipStream_t stream) {
    if (rows <= 0) return;
    if (act == Act::BF16) {
        hipLaunchKernelGGL(residual_add3_rmsnorm_dup_kernel<uint16_t>, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
                           stream, static_cast<const uint16_t *>(a), static_cast<const uint16_t *>(b),
                           static_cast<const uint16_t *>(c), w, static_cast<uint16_t *>(out1),
                           static_cast<uint16_t *>(out2), rows, D, eps);
    } else {
        hipLaunchKernelGGL(residual_add3_rmsnorm_dup_kernel<float>, dim3(static_cast<unsigned>(rows)), dim3(256), 0,
                           stream, static_cast<const float *>(a), static_cast<const float *>(b),
                           static_cast<const float *>(c), w, static_cast<float *>(out1), static_cast<float *>(out2),
                           rows, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "residual_add3_rmsnorm_dup launch");
}

void layernorm_f32(const void *x, const float *w, const float *b, void *out, int64_t T, int64_t D, float eps,
                   Act act_in, Act act_out, hipStream_t stream) {
    if (T <= 0) return;
    if (act_in == Act::BF16 && act_out == Act::BF16) {
        hipLaunchKernelGGL((layernorm_kernel<uint16_t, uint16_t>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, b, static_cast<uint16_t *>(out), T, D, eps);
    } else if (act_in == Act::BF16 && act_out == Act::F32) {
        hipLaunchKernelGGL((layernorm_kernel<uint16_t, float>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const uint16_t *>(x), w, b, static_cast<float *>(out), T, D, eps);
    } else if (act_in == Act::F32 && act_out == Act::BF16) {
        hipLaunchKernelGGL((layernorm_kernel<float, uint16_t>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, b, static_cast<uint16_t *>(out), T, D, eps);
    } else {
        hipLaunchKernelGGL((layernorm_kernel<float, float>), dim3((unsigned)T), dim3(256), 0, stream,
                           static_cast<const float *>(x), w, b, static_cast<float *>(out), T, D, eps);
    }
    FAF_HIP_CHECK(hipGetLastError(), "layernorm_f32 launch");
}

}  // namespace faf::kernels
