#include "linalg/simd_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <immintrin.h>
#include <intrin.h>
#define TPMSHX_HAS_X86_AVX2_INTRIN 1
#elif (defined(__x86_64__) || defined(__amd64__)) && defined(__AVX2__) && defined(__FMA__)
#include <cpuid.h>
#include <immintrin.h>
#define TPMSHX_HAS_X86_AVX2_INTRIN 1
#else
#define TPMSHX_HAS_X86_AVX2_INTRIN 0
#endif

namespace tpmshx::simd {
namespace {

bool detect_avx2_fma() noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
#if defined(_MSC_VER)
    int info[4]{0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    const bool fma = (ecx & (1u << 12)) != 0;
    if (!osxsave || !avx || !fma) return false;
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 5)) != 0;
#endif
#else
    return false;
#endif
}

#if TPMSHX_HAS_X86_AVX2_INTRIN
inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    const __m128d shuf = _mm_unpackhi_pd(s, s);
    return _mm_cvtsd_f64(_mm_add_sd(s, shuf));
}
#endif

}  // namespace

bool has_avx2_fma() noexcept {
    static const bool supported = detect_avx2_fma();
    return supported;
}

void f64_to_f32_range(const double* src, float* dst, std::size_t lo, std::size_t hi) noexcept {
    std::size_t i = lo;
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        for (; i + 8 <= hi; i += 8) {
            const __m128 f0 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i));
            const __m128 f1 = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4));
            _mm_storeu_ps(dst + i, f0);
            _mm_storeu_ps(dst + i + 4, f1);
        }
    }
#endif
    for (; i < hi; ++i) dst[i] = static_cast<float>(src[i]);
}

void csr_spmv_f64_range(const int* outer, const int* inner, const double* vals,
                        const double* x, double* y,
                        std::size_t r_lo, std::size_t r_hi) noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        for (std::size_t r = r_lo; r < r_hi; ++r) {
            const int b = outer[r], e = outer[r + 1];
            int k = b;
            __m256d acc = _mm256_setzero_pd();
            for (; k + 4 <= e; k += 4) {
                const __m256d av = _mm256_loadu_pd(vals + k);
                const __m256d xv = _mm256_set_pd(x[inner[k + 3]], x[inner[k + 2]],
                                                 x[inner[k + 1]], x[inner[k]]);
                acc = _mm256_fmadd_pd(av, xv, acc);
            }
            double sum = hsum256_pd(acc);
            for (; k < e; ++k) sum = std::fma(vals[k], x[inner[k]], sum);
            y[r] = sum;
        }
        return;
    }
#endif
    for (std::size_t r = r_lo; r < r_hi; ++r) {
        double sum = 0.;
        const int b = outer[r], e = outer[r + 1];
        for (int k = b; k < e; ++k) sum += vals[k] * x[inner[k]];
        y[r] = sum;
    }
}

void csr_residual_f32_range(const int* outer, const int* inner, const float* vals_f32,
                            const double* x, const double* rhs, double* out,
                            std::size_t r_lo, std::size_t r_hi) noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        for (std::size_t r = r_lo; r < r_hi; ++r) {
            const int b = outer[r], e = outer[r + 1];
            int k = b;
            __m256d acc = _mm256_setzero_pd();
            for (; k + 4 <= e; k += 4) {
                const __m256d av = _mm256_cvtps_pd(_mm_loadu_ps(vals_f32 + k));
                const __m256d xv = _mm256_set_pd(x[inner[k + 3]], x[inner[k + 2]],
                                                 x[inner[k + 1]], x[inner[k]]);
                acc = _mm256_fmadd_pd(av, xv, acc);
            }
            double sum = hsum256_pd(acc);
            for (; k < e; ++k) sum = std::fma(static_cast<double>(vals_f32[k]), x[inner[k]], sum);
            out[r] = rhs[r] - sum;
        }
        return;
    }
#endif
    for (std::size_t r = r_lo; r < r_hi; ++r) {
        double sum = 0.;
        const int b = outer[r], e = outer[r + 1];
        for (int k = b; k < e; ++k) sum += static_cast<double>(vals_f32[k]) * x[inner[k]];
        out[r] = rhs[r] - sum;
    }
}

void ras_ilu0_trisolve_f32(int m, const int* rp, const int* ci, const int* dp,
                           const float* lv, const float* id, float* x) noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        for (int i = 0; i < m; ++i) {
            float s = x[i];
            const int b = rp[i], d = dp[i];
            int k = b;
            for (; k + 4 <= d; k += 4) {
                const float t0 = lv[k] * x[ci[k]] + lv[k + 1] * x[ci[k + 1]];
                const float t1 = lv[k + 2] * x[ci[k + 2]] + lv[k + 3] * x[ci[k + 3]];
                s -= (t0 + t1);
            }
            for (; k < d; ++k) s -= lv[k] * x[ci[k]];
            x[i] = s;
        }
        for (int i = m - 1; i >= 0; --i) {
            float s = x[i];
            const int d = dp[i], e = rp[i + 1];
            int k = d + 1;
            for (; k + 4 <= e; k += 4) {
                const float t0 = lv[k] * x[ci[k]] + lv[k + 1] * x[ci[k + 1]];
                const float t1 = lv[k + 2] * x[ci[k + 2]] + lv[k + 3] * x[ci[k + 3]];
                s -= (t0 + t1);
            }
            for (; k < e; ++k) s -= lv[k] * x[ci[k]];
            x[i] = s * id[i];
        }
        return;
    }
#endif
    for (int i = 0; i < m; ++i) {
        float s = x[i];
        const int b = rp[i], d = dp[i];
        for (int k = b; k < d; ++k) s -= lv[k] * x[ci[k]];
        x[i] = s;
    }
    for (int i = m - 1; i >= 0; --i) {
        float s = x[i];
        const int d = dp[i], e = rp[i + 1];
        for (int k = d + 1; k < e; ++k) s -= lv[k] * x[ci[k]];
        x[i] = s * id[i];
    }
}

void pressure_spmv_line_f64(std::size_t base, std::size_t nz, std::size_t sx, std::size_t sy,
                            const double* dp, const double* cx, const double* cy, const double* cz,
                            const double* xp, double* op) noexcept {
    std::size_t k = 1;
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        for (; k + 4 <= nz - 1; k += 4) {
            const std::size_t p = base + k;
            __m256d acc = _mm256_mul_pd(_mm256_loadu_pd(dp + p), _mm256_loadu_pd(xp + p));
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cx + p - sx), _mm256_loadu_pd(xp + p - sx), acc);
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cx + p), _mm256_loadu_pd(xp + p + sx), acc);
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cy + p - sy), _mm256_loadu_pd(xp + p - sy), acc);
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cy + p), _mm256_loadu_pd(xp + p + sy), acc);
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cz + p - 1), _mm256_loadu_pd(xp + p - 1), acc);
            acc = _mm256_fnmadd_pd(_mm256_loadu_pd(cz + p), _mm256_loadu_pd(xp + p + 1), acc);
            _mm256_storeu_pd(op + p, acc);
        }
    }
#endif
    for (; k + 1 < nz; ++k) {
        const std::size_t p = base + k;
        op[p] = dp[p] * xp[p] - cx[p - sx] * xp[p - sx] - cx[p] * xp[p + sx]
              - cy[p - sy] * xp[p - sy] - cy[p] * xp[p + sy]
              - cz[p - 1] * xp[p - 1] - cz[p] * xp[p + 1];
    }
}

void pressure_rb_gs_line_f32(std::size_t base, std::size_t k_begin, std::size_t nz,
                             std::size_t sx, std::size_t sy,
                             const float* bp, const float* idp,
                             const float* cx, const float* cy, const float* cz,
                             float* xp) noexcept {
    std::size_t k = k_begin;
    // Unrolled stride-2 loop; with /arch:AVX2 the compiler emits scalar/packed FMA cleanly.
    for (; k + 1 < nz; k += 2) {
        const std::size_t p = base + k;
        float sum = bp[p];
        sum = std::fma(cx[p - sx], xp[p - sx], sum);
        sum = std::fma(cx[p], xp[p + sx], sum);
        sum = std::fma(cy[p - sy], xp[p - sy], sum);
        sum = std::fma(cy[p], xp[p + sy], sum);
        sum = std::fma(cz[p - 1], xp[p - 1], sum);
        sum = std::fma(cz[p], xp[p + 1], sum);
        xp[p] = sum * idp[p];
    }
}

void arnoldi_dots_f64_range(const double* V, std::size_t col_stride, const double* w,
                            int cols, std::size_t lo, std::size_t hi, double* h_out) noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        int j = 0;
        for (; j + 4 <= cols; j += 4) {
            const double* v0 = V + static_cast<std::size_t>(j + 0) * col_stride;
            const double* v1 = V + static_cast<std::size_t>(j + 1) * col_stride;
            const double* v2 = V + static_cast<std::size_t>(j + 2) * col_stride;
            const double* v3 = V + static_cast<std::size_t>(j + 3) * col_stride;
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            std::size_t i = lo;
            for (; i + 4 <= hi; i += 4) {
                const __m256d wv = _mm256_loadu_pd(w + i);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(v0 + i), wv, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + i), wv, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + i), wv, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(v3 + i), wv, a3);
            }
            double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1), s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
            for (; i < hi; ++i) {
                const double wi = w[i];
                s0 = std::fma(v0[i], wi, s0);
                s1 = std::fma(v1[i], wi, s1);
                s2 = std::fma(v2[i], wi, s2);
                s3 = std::fma(v3[i], wi, s3);
            }
            h_out[j + 0] = s0; h_out[j + 1] = s1; h_out[j + 2] = s2; h_out[j + 3] = s3;
        }
        for (; j < cols; ++j) {
            const double* vj = V + static_cast<std::size_t>(j) * col_stride;
            __m256d a0 = _mm256_setzero_pd();
            std::size_t i = lo;
            for (; i + 4 <= hi; i += 4) {
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(vj + i), _mm256_loadu_pd(w + i), a0);
            }
            double s0 = hsum256_pd(a0);
            for (; i < hi; ++i) s0 = std::fma(vj[i], w[i], s0);
            h_out[j] = s0;
        }
        return;
    }
#endif
    for (int j = 0; j < cols; ++j) {
        const double* vj = V + static_cast<std::size_t>(j) * col_stride;
        double s = 0.;
        for (std::size_t i = lo; i < hi; ++i) s += vj[i] * w[i];
        h_out[j] = s;
    }
}

double arnoldi_axpy_sqnorm_f64_range(const double* V, std::size_t col_stride, const double* h,
                                     int cols, std::size_t lo, std::size_t hi, double* w) noexcept {
#if TPMSHX_HAS_X86_AVX2_INTRIN
    if (has_avx2_fma()) {
        __m256d nrm_acc = _mm256_setzero_pd();
        std::size_t i = lo;
        for (; i + 4 <= hi; i += 4) {
            __m256d wv = _mm256_loadu_pd(w + i);
            int j = 0;
            for (; j + 4 <= cols; j += 4) {
                wv = _mm256_fnmadd_pd(_mm256_loadu_pd(V + static_cast<std::size_t>(j + 0) * col_stride + i), _mm256_set1_pd(h[j + 0]), wv);
                wv = _mm256_fnmadd_pd(_mm256_loadu_pd(V + static_cast<std::size_t>(j + 1) * col_stride + i), _mm256_set1_pd(h[j + 1]), wv);
                wv = _mm256_fnmadd_pd(_mm256_loadu_pd(V + static_cast<std::size_t>(j + 2) * col_stride + i), _mm256_set1_pd(h[j + 2]), wv);
                wv = _mm256_fnmadd_pd(_mm256_loadu_pd(V + static_cast<std::size_t>(j + 3) * col_stride + i), _mm256_set1_pd(h[j + 3]), wv);
            }
            for (; j < cols; ++j) {
                wv = _mm256_fnmadd_pd(_mm256_loadu_pd(V + static_cast<std::size_t>(j) * col_stride + i), _mm256_set1_pd(h[j]), wv);
            }
            _mm256_storeu_pd(w + i, wv);
            nrm_acc = _mm256_fmadd_pd(wv, wv, nrm_acc);
        }
        double sq = hsum256_pd(nrm_acc);
        for (; i < hi; ++i) {
            double wi = w[i];
            for (int j = 0; j < cols; ++j) wi = std::fma(-V[static_cast<std::size_t>(j) * col_stride + i], h[j], wi);
            w[i] = wi;
            sq = std::fma(wi, wi, sq);
        }
        return sq;
    }
#endif
    double sq = 0.;
    for (std::size_t i = lo; i < hi; ++i) {
        double wi = w[i];
        for (int j = 0; j < cols; ++j) wi -= V[static_cast<std::size_t>(j) * col_stride + i] * h[j];
        w[i] = wi;
        sq += wi * wi;
    }
    return sq;
}

}  // namespace tpmshx::simd
