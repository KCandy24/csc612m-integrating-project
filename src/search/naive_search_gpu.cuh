// =====================================================================
// NaiveSearchGPU: brute-force filtered top-K search (CUDA).
//
// Same interface and rules as NaiveSearch (CPU):
//   ALL query tags required: (doc & q) == q on every word.
//   Score = dot product. Higher wins; on a tie, lower doc id wins.
//
// Layout: vectors and masks are stored TRANSPOSED on the device
// (dim x n and words x n) so that thread i reading element d touches
// address d*n + i -> neighbouring threads read neighbouring memory.
//
// Build with --fmad=false so dot products round exactly like the CPU.
// =====================================================================
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess)                                                  \
            throw std::runtime_error(std::string("CUDA error: ") +                \
                                     cudaGetErrorString(err_));                   \
    } while (0)

namespace gpu_detail {

constexpr int SCORE_THREADS = 256;  // threads per block, scoring kernel
constexpr int TOPK_THREADS = 256;   // threads per block, top-K kernel (power of 2)
constexpr int TOPK_BLOCKS = 64;     // blocks in the top-K kernel

// true if (sa, ia) ranks above (sb, ib). id < 0 means "empty slot" (always loses).
__host__ __device__ inline bool better(float sa, int ia, float sb, int ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    if (sa != sb) return sa > sb;
    return ia < ib;
}

// Kernel 1: one thread per document. Writes -inf if the doc fails the tag filter.
__global__ void score_kernel(const float *vt, const uint32_t *mt, const float *query,
                             const uint32_t *qmask, int n, int dim, int words,
                             float *scores) {
    extern __shared__ float smem[];
    float *sq = smem;                                   // dim floats
    uint32_t *sm = reinterpret_cast<uint32_t *>(smem + dim);  // words uint32

    for (int t = threadIdx.x; t < dim; t += blockDim.x) sq[t] = query[t];
    for (int t = threadIdx.x; t < words; t += blockDim.x) sm[t] = qmask[t];
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // filter first (same as the CPU version)
    for (int w = 0; w < words; w++) {
        if ((mt[(size_t)w * n + i] & sm[w]) != sm[w]) {
            scores[i] = -INFINITY;
            return;
        }
    }

    // sequential accumulation, same order as the CPU loop
    float s = 0.0f;
    for (int d = 0; d < dim; d++) {
        s = __fadd_rn(s, __fmul_rn(sq[d], vt[(size_t)d * n + i]));
    }
    scores[i] = s;
}

// Kernel 2: each block finds its own top-k by k rounds of "best remaining".
// Writes k candidates per block (id = -1 if the block ran out).
__global__ void topk_kernel(float *scores, int n, int k, float *out_scores, int *out_ids) {
    __shared__ float s_score[TOPK_THREADS];
    __shared__ int s_id[TOPK_THREADS];

    const int stride = gridDim.x * blockDim.x;

    for (int r = 0; r < k; r++) {
        float bs = -INFINITY;
        int bi = -1;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            float s = scores[i];
            if (s != -INFINITY && better(s, i, bs, bi)) {
                bs = s;
                bi = i;
            }
        }
        s_score[threadIdx.x] = bs;
        s_id[threadIdx.x] = bi;
        __syncthreads();

        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (threadIdx.x < off) {
                if (better(s_score[threadIdx.x + off], s_id[threadIdx.x + off],
                           s_score[threadIdx.x], s_id[threadIdx.x])) {
                    s_score[threadIdx.x] = s_score[threadIdx.x + off];
                    s_id[threadIdx.x] = s_id[threadIdx.x + off];
                }
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            out_scores[blockIdx.x * k + r] = s_score[0];
            out_ids[blockIdx.x * k + r] = s_id[0];
            if (s_id[0] >= 0) scores[s_id[0]] = -INFINITY;  // remove from later rounds
        }
        __syncthreads();
    }
}

}  // namespace gpu_detail

class NaiveSearchGPU {
public:
    // vectors: n * dim floats, masks: n * words uint32 words, both row-major (host).
    NaiveSearchGPU(const float *vectors, const uint32_t *masks, int n, int dim, int words)
        : n_(n), dim_(dim), words_(words) {
        // transpose on the host, then upload once
        std::vector<float> vt((size_t)n * dim);
        for (int i = 0; i < n; i++)
            for (int d = 0; d < dim; d++) vt[(size_t)d * n + i] = vectors[(size_t)i * dim + d];
        std::vector<uint32_t> mt((size_t)n * words);
        for (int i = 0; i < n; i++)
            for (int w = 0; w < words; w++) mt[(size_t)w * n + i] = masks[(size_t)i * words + w];

        CUDA_CHECK(cudaMalloc(&d_vt_, vt.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mt_, mt.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_query_, (size_t)dim * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qmask_, (size_t)words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scores_, (size_t)n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_vt_, vt.data(), vt.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mt_, mt.data(), mt.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    ~NaiveSearchGPU() {
        cudaFree(d_vt_);
        cudaFree(d_mt_);
        cudaFree(d_query_);
        cudaFree(d_qmask_);
        cudaFree(d_scores_);
        cudaFree(d_cand_scores_);
        cudaFree(d_cand_ids_);
    }

    NaiveSearchGPU(const NaiveSearchGPU &) = delete;
    NaiveSearchGPU &operator=(const NaiveSearchGPU &) = delete;

    int dim() const { return dim_; }
    int words() const { return words_; }

    // Same contract as NaiveSearch::search.
    int search(const float *query, const uint32_t *query_mask, int k,
               int *out_ids, float *out_scores) {
        using namespace gpu_detail;
        if (k <= 0) return 0;

        ensure_candidate_buffers(k);

        CUDA_CHECK(cudaMemcpy(d_query_, query, (size_t)dim_ * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qmask_, query_mask, (size_t)words_ * sizeof(uint32_t), cudaMemcpyHostToDevice));

        int blocks = (n_ + SCORE_THREADS - 1) / SCORE_THREADS;
        size_t shmem = ((size_t)dim_ + words_) * sizeof(float);
        score_kernel<<<blocks, SCORE_THREADS, shmem>>>(d_vt_, d_mt_, d_query_, d_qmask_,
                                                        n_, dim_, words_, d_scores_);
        CUDA_CHECK(cudaGetLastError());

        topk_kernel<<<TOPK_BLOCKS, TOPK_THREADS>>>(d_scores_, n_, k, d_cand_scores_, d_cand_ids_);
        CUDA_CHECK(cudaGetLastError());

        // blocking copies also synchronise with the kernels above
        size_t total = (size_t)TOPK_BLOCKS * k;
        std::vector<float> cs(total);
        std::vector<int> ci(total);
        CUDA_CHECK(cudaMemcpy(cs.data(), d_cand_scores_, total * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ci.data(), d_cand_ids_, total * sizeof(int), cudaMemcpyDeviceToHost));

        // merge per-block candidates with the same ranking rule
        std::vector<int> order;
        order.reserve(total);
        for (size_t j = 0; j < total; j++)
            if (ci[j] >= 0) order.push_back((int)j);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return better(cs[a], ci[a], cs[b], ci[b]);
        });

        int count = std::min<int>(k, (int)order.size());
        for (int j = 0; j < count; j++) {
            out_ids[j] = ci[order[j]];
            out_scores[j] = cs[order[j]];
        }
        return count;
    }

private:
    int n_, dim_, words_;
    float *d_vt_ = nullptr;
    uint32_t *d_mt_ = nullptr;
    float *d_query_ = nullptr;
    uint32_t *d_qmask_ = nullptr;
    float *d_scores_ = nullptr;
    float *d_cand_scores_ = nullptr;
    int *d_cand_ids_ = nullptr;
    int cand_k_ = 0;

    void ensure_candidate_buffers(int k) {
        if (k <= cand_k_) return;
        cudaFree(d_cand_scores_);
        cudaFree(d_cand_ids_);
        size_t total = (size_t)gpu_detail::TOPK_BLOCKS * k;
        CUDA_CHECK(cudaMalloc(&d_cand_scores_, total * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cand_ids_, total * sizeof(int)));
        cand_k_ = k;
    }
};
