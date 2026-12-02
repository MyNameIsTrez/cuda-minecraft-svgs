// Times the claims from figure 4 of cuda-minecraft-svgs on real hardware.
//   nvcc -O3 -arch=native -o bench bench.cu && ./bench
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---------------------------------------------------------------- coalescing
// Every warp owns a 32-line region (32 lines * 32 words = 1024 floats), so every pattern touches
// the same total address range. A pattern only changes WHICH word each lane reads.
enum Pattern { IDENTITY, PLUS1_WRAP, FIVE_TIMES, STRIDE2, STRIDE32, NO_WRAP_PLUS1 };

__device__ __forceinline__ int word_of(int p, int lane) {
    switch (p) {
    case IDENTITY:      return lane;                // lane i reads word i: 1 line
    case PLUS1_WRAP:    return (lane + 1) % 32;     // a shuffle of one line: 1 line
    case FIVE_TIMES:    return (lane * 5) % 32;     // a permutation of one line: 1 line
    case STRIDE2:       return lane * 2;            // 64 words: 2 lines
    case STRIDE32:      return lane * 32;           // 1024 words: 32 lines
    default:            return lane + 1;            // words 1..32: straddles 2 lines
    }
}

template <int P>
__global__ void gather(const float* __restrict__ data, float* __restrict__ out) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    float v = data[(size_t)warp * 1024 + word_of(P, lane)];
    if (v == 123456.0f) out[0] = v;                 // keeps the load alive, almost never true
}

// ---------------------------------------------------------------- divergence
// Both arms are a real loop of dependent FMAs with a runtime trip count, so the compiler cannot
// turn the if/else into predication or merge the arms.
enum Branch { UNIFORM_A, UNIFORM_B, HALF_AND_HALF, ONE_LANE_ODD };

template <int B>
__global__ void diverge(float* __restrict__ out, int iters) {
    int tid  = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32;
    int warp = tid / 32;
    bool takeA;
    if (B == UNIFORM_A)           takeA = true;
    else if (B == UNIFORM_B)      takeA = false;
    else if (B == HALF_AND_HALF)  takeA = (lane & 1) == 0;       // 16 lanes each way in every warp
    else                          takeA = lane != 0;             // 31 lanes one way, 1 lane the other
    float x = tid * 1e-6f + 1.0f;
    if (takeA) {
        for (int i = 0; i < iters; i++) x = fmaf(x, 1.0001f, 0.5f);
    } else {
        for (int i = 0; i < iters; i++) x = fmaf(x, 0.9999f, 0.25f);
    }
    out[tid] = x + warp * 0.0f;
}

// ---------------------------------------------------------------- harness
template <typename F>
float time_ms(F launch, int reps, void* flush, size_t flush_bytes) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
    float best = 1e30f, total = 0;
    for (int r = 0; r < reps + 1; r++) {            // the first run is a warm-up and is not counted
        if (flush) CHECK(cudaMemset(flush, r & 0xff, flush_bytes));   // evicts the L2 between runs
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(a));
        launch();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        float ms; CHECK(cudaEventElapsedTime(&ms, a, b));
        if (r > 0) { total += ms; if (ms < best) best = ms; }
    }
    CHECK(cudaGetLastError());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return total / reps;
}

int main() {
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, %d SMs, L2 %d MB\n\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize >> 20);

    // ---- coalescing: 1M warps, each reads one float per lane
    const int block = 256;
    const int W = 1 << 17;                                          // 131072 warps = 4M threads
    const size_t bytes = (size_t)W * 1024 * sizeof(float);          // 512 MiB: 32 lines per warp
    const int T = W * 32;
    float *data, *out, *flush;
    size_t flush_bytes = (size_t)256 << 20;
    CHECK(cudaMalloc(&data, bytes));
    CHECK(cudaMalloc(&out, (size_t)T * sizeof(float)));
    CHECK(cudaMalloc(&flush, flush_bytes));
    CHECK(cudaMemset(data, 0, bytes));

    struct Row { const char* name; const char* lines; float ms; };
    Row rows[6];
    #define RUN(P, NAME, LINES, IDX) \
        rows[IDX] = { NAME, LINES, time_ms([&] { gather<P><<<T / block, block>>>(data, out); }, 20, flush, flush_bytes) }
    RUN(IDENTITY,      "lane i reads word i",          "1",  0);
    RUN(PLUS1_WRAP,    "word (i + 1) % 32",            "1",  1);
    RUN(FIVE_TIMES,    "word 5 * i % 32",              "1",  2);
    RUN(NO_WRAP_PLUS1, "word i + 1 (no wrap)",         "2",  3);
    RUN(STRIDE2,       "word 2 * i",                   "2",  4);
    RUN(STRIDE32,      "word 32 * i",                  "32", 5);

    printf("Coalescing: %d warps, one 4-byte load per lane, L2 flushed between runs\n", W);
    printf("%-26s %6s %10s %10s\n", "pattern", "lines", "ms", "vs word i");
    for (int i = 0; i < 6; i++)
        printf("%-26s %6s %10.3f %9.2fx\n", rows[i].name, rows[i].lines, rows[i].ms, rows[i].ms / rows[0].ms);

    // ---- divergence: compute bound, arms of equal length
    const int iters = 4096, dthreads = 1 << 22;
    float* dout; CHECK(cudaMalloc(&dout, (size_t)dthreads * sizeof(float)));
    float d[4];
    d[0] = time_ms([&] { diverge<UNIFORM_A><<<dthreads / block, block>>>(dout, iters); },       10, nullptr, 0);
    d[1] = time_ms([&] { diverge<UNIFORM_B><<<dthreads / block, block>>>(dout, iters); },       10, nullptr, 0);
    d[2] = time_ms([&] { diverge<HALF_AND_HALF><<<dthreads / block, block>>>(dout, iters); },   10, nullptr, 0);
    d[3] = time_ms([&] { diverge<ONE_LANE_ODD><<<dthreads / block, block>>>(dout, iters); },    10, nullptr, 0);
    printf("\nDivergence: %d threads, %d dependent FMAs per arm\n", dthreads, iters);
    printf("%-34s %10s %10s\n", "case", "ms", "vs uniform");
    const char* names[4] = {"all lanes take arm A", "all lanes take arm B",
                            "16 lanes A, 16 lanes B", "31 lanes A, 1 lane B"};
    for (int i = 0; i < 4; i++) printf("%-34s %10.3f %9.2fx\n", names[i], d[i], d[i] / d[0]);

    cudaFree(data); cudaFree(out); cudaFree(flush); cudaFree(dout);
    return 0;
}
