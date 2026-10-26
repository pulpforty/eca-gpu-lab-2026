/* ============================================================
 * Task 1 : 1D Stencil
 * ============================================================
 *
 * A 1D stencil replaces every element with a weighted sum of itself and
 * its RADIUS neighbours on each side. With RADIUS = 3 each output element
 * reads 7 inputs:
 *
 *     out[i] = in[i-3] + in[i-2] + in[i-1] + in[i] + in[i+1] + in[i+2] + in[i+3]
 *
 * Indices outside the array contribute 0, exactly as in the 1D convolution
 * example in the README. So out[0] = in[0] + in[1] + in[2] + in[3], with the
 * three taps that fall off the left edge contributing nothing.
 *
 * Read stencil_cpu() below - it is the definition of correct, and your
 * kernels must match it exactly.
 *
 * You write TWO kernels:
 *
 *   TODO 1  stencil_naive  - every thread reads its 7 inputs from global
 *                            memory. Straightforward. Get this right first.
 *
 *   TODO 2  stencil_tiled  - each BLOCK cooperatively loads the elements it
 *                            needs into __shared__ memory once, then every
 *                            thread reads from there. This is the real
 *                            exercise.
 *
 * Why tiling is worth doing: in the naive version each element of `in` is
 * read 7 times from global memory, once by each of the 7 threads that need
 * it. Shared memory is on-chip and roughly two orders of magnitude faster
 * to reach than global memory, so loading each element once into shared
 * memory and reading it 7 times from there is the whole idea.
 *
 * Build & run:
 *     source ../source_modules.sh
 *     nvcc -O2 -arch=sm_80 -o stencil stencil.cu && ./stencil
 *
 * Check for out-of-bounds accesses (this is marked, see the README):
 *     compute-sanitizer ./stencil
 */

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(call) do {                                                      \
    cudaError_t _e = (call);                                               \
    if (_e != cudaSuccess) {                                               \
        printf("CUDA error %s:%d -> %s\n", __FILE__, __LINE__,             \
               cudaGetErrorString(_e));                                    \
        exit(1);                                                           \
    }                                                                      \
} while (0)

#define RADIUS      3
#define BLOCK_SIZE  256
#define N           (1 << 22)        /* 4,194,304 elements */


/* ---------------- the CPU reference: this defines "correct" ------------ */
void stencil_cpu(const float *in, float *out, int n)
{
    for (int i = 0; i < n; i++) {
        float r = 0.0f;
        for (int d = -RADIUS; d <= RADIUS; d++) {
            int j = i + d;
            if (j >= 0 && j < n) r += in[j];   /* outside the array -> 0 */
        }
        out[i] = r;
    }
}


/* =================== TODO 1: the naive version ===================
 *
 * One thread per output element, reading straight from global memory.
 *
 * Steps:
 *   - compute this thread's global index
 *   - return immediately if it is past the end of the array
 *   - sum the 2*RADIUS+1 taps, skipping any whose index falls outside
 *     the array (those contribute 0)
 *   - store the result
 *
 * No shared memory here. This is your correctness baseline: when the tiled
 * version below disagrees with the CPU, you want a working GPU kernel to
 * compare against so you know the bug is in the tiling, not the arithmetic.
 */
__global__ void stencil_naive(const float *in, float *out, int n)
{
    /* TODO 1: your code here */
}


/* =================== TODO 2: the tiled version ===================
 *
 * Each block handles BLOCK_SIZE consecutive output elements. To compute
 * them it needs BLOCK_SIZE + 2*RADIUS input elements: its own slice, plus
 * RADIUS extra on each side. Those extras are called HALO (or ghost) cells.
 *
 *            |<--------- what one block must LOAD ---------->|
 *            [ halo ][ the block's own BLOCK_SIZE elements ][ halo ]
 *             RADIUS                                         RADIUS
 *                    |<--- what one block WRITES OUT  ---->|
 *
 * Steps:
 *   1. declare a __shared__ array of BLOCK_SIZE + 2*RADIUS floats.
 *      Its size must be a compile-time constant.
 *
 *   2. every thread loads its own element into the tile, at tile index
 *      threadIdx.x + RADIUS. Mind the offset: global index i maps to
 *      tile index threadIdx.x + RADIUS, NOT to threadIdx.x. Using a global
 *      index to address a per-block tile is the most common bug here.
 *
 *   3. the first RADIUS threads additionally load the halo on both sides.
 *      At the first and last block these reads fall outside the array, so
 *      they need their own bounds check: store 0 when the index is out of
 *      range, which is what makes the zero-padding rule come out right.
 *
 *      Leaving this check out is the classic bug in this exercise, and it
 *      is why the harness surrounds the input with a POISON value - so that
 *      an unguarded read produces an obviously wrong number instead of
 *      quietly picking up whatever was in memory.
 *
 *   4. __syncthreads(). Every thread in the block must wait here until all
 *      the loads above are complete, because the next step reads tile
 *      entries that OTHER threads wrote. Without this barrier a thread can
 *      read a tile slot before its owner has filled it.
 *
 *      Note what __syncthreads() does and does not do. It synchronises the
 *      threads of ONE block. It says nothing about other blocks, which may
 *      not even be running yet.
 *
 *   5. compute the output by summing 2*RADIUS+1 consecutive tile entries
 *      centred on this thread's own slot, and write it to global memory.
 *      Note that with the halo loaded correctly there is no special case
 *      here - the zero-padding is already baked into the tile.
 *
 * A warning about testing: a missing or misplaced __syncthreads() often
 * produces correct output anyway on a small input, because the threads
 * involved happened to be in the same warp and therefore already in step.
 * Passing once is not evidence of correctness. Run it several times, and
 * run compute-sanitizer --tool racecheck.
 */
__global__ void stencil_tiled(const float *in, float *out, int n)
{
    /* TODO 2: your code here */
}


/* ------------------------------------------------------------------ */
/* Everything below is the test harness. You do not need to change it. */
/* ------------------------------------------------------------------ */

#define POISON 99999.0f
#define GUARD  256

static int check(const char *name, const float *got, const float *ref, int n)
{
    int bad = 0, first = -1, poisoned = 0, all_zero = 1;
    int bad_at_ends = 0, bad_near_block_edge = 0;

    for (int i = 0; i < n; i++) {
        if (got[i] != 0.0f) all_zero = 0;
        if (got[i] > POISON / 2) poisoned = 1;
        float d = got[i] - ref[i];
        if (d < 0) d = -d;
        if (d > 1e-3f) {
            if (first < 0) first = i;
            bad++;
            if (i < RADIUS || i >= n - RADIUS) bad_at_ends++;
            int m = i % BLOCK_SIZE;
            if (m < RADIUS || m >= BLOCK_SIZE - RADIUS) bad_near_block_edge++;
        }
    }

    if (bad == 0) { printf("  %-16s PASS\n", name); return 0; }

    printf("  %-16s FAIL - %d of %d elements wrong, first at i=%d\n",
           name, bad, n, first);
    printf("                   got %.1f, expected %.1f\n", got[first], ref[first]);

    /* Classify on the DISTRIBUTION of failures, not just the first one.
     * Index 0 is always within RADIUS of an end, so testing `first` alone
     * reports "the ends are wrong" for almost every possible bug. */
    if (all_zero)
        printf("                   -> output is entirely zero. Did you write the\n"
               "                      kernel body, and is it being launched?\n");
    else if (poisoned)
        printf("                   -> output contains the POISON value. You read\n"
               "                      outside the input array: a halo load is\n"
               "                      missing its bounds check.\n");
    else if (bad == bad_at_ends)
        printf("                   -> ONLY the first/last %d elements are wrong.\n"
               "                      Indices outside the array must contribute 0.\n",
               RADIUS);
    else if (bad > n / 2)
        printf("                   -> most of the output is wrong, so this is not\n"
               "                      an edge case. Either your tile indexing is\n"
               "                      off (a global index used to address a\n"
               "                      per-block tile does this), or the whole\n"
               "                      block is reading the tile before it is\n"
               "                      filled - check __syncthreads().\n");
    else if (bad_near_block_edge * 10 >= bad * 9)
        printf("                   -> %d%% of the failures sit within %d of a\n"
               "                      block boundary (BLOCK_SIZE = %d). Your halo\n"
               "                      cells are wrong, or __syncthreads() is\n"
               "                      missing or in the wrong place.\n",
               100 * bad_near_block_edge / bad, RADIUS, BLOCK_SIZE);
    else
        printf("                   -> check your index arithmetic by hand for\n"
               "                      i = %d.\n", first);
    return 1;
}


int main()
{
    size_t bytes = (size_t) N * sizeof(float);

    /* The input buffer is surrounded by GUARD elements set to POISON.
     * A kernel that reads past either end of the real data picks up a
     * huge value instead of whatever happened to be in memory, so the
     * mistake shows up as an obviously wrong number rather than passing
     * by luck. Unguarded halo reads usually land on something close to
     * zero and the test passes - which teaches exactly the wrong lesson. */
    float *h_base = (float *) malloc(bytes + 2 * GUARD * sizeof(float));
    for (int i = 0; i < N + 2 * GUARD; i++) h_base[i] = POISON;
    float *h_in = h_base + GUARD;
    for (int i = 0; i < N; i++) h_in[i] = (float) (i % 100);

    float *h_ref    = (float *) malloc(bytes);
    float *h_naive  = (float *) malloc(bytes);
    float *h_tiled  = (float *) malloc(bytes);
    stencil_cpu(h_in, h_ref, N);

    float *d_base, *d_naive, *d_tiled;
    CK(cudaMalloc(&d_base,  bytes + 2 * GUARD * sizeof(float)));
    CK(cudaMalloc(&d_naive, bytes));
    CK(cudaMalloc(&d_tiled, bytes));
    CK(cudaMemcpy(d_base, h_base, bytes + 2 * GUARD * sizeof(float),
                  cudaMemcpyHostToDevice));
    float *d_in = d_base + GUARD;

    CK(cudaMemset(d_naive, 0, bytes));
    CK(cudaMemset(d_tiled, 0, bytes));

    int blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
    printf("N = %d, block = %d, grid = %d, radius = %d\n\n",
           N, BLOCK_SIZE, blocks, RADIUS);

    cudaEvent_t t0, t1;
    float ms_naive = 0.0f, ms_tiled = 0.0f;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));

    /* ---- naive ---- */
    stencil_naive<<<blocks, BLOCK_SIZE>>>(d_in, d_naive, N);   /* warm-up */
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t0));
    stencil_naive<<<blocks, BLOCK_SIZE>>>(d_in, d_naive, N);
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms_naive, t0, t1));
    CK(cudaMemcpy(h_naive, d_naive, bytes, cudaMemcpyDeviceToHost));

    /* ---- tiled ---- */
    stencil_tiled<<<blocks, BLOCK_SIZE>>>(d_in, d_tiled, N);   /* warm-up */
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(t0));
    stencil_tiled<<<blocks, BLOCK_SIZE>>>(d_in, d_tiled, N);
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    CK(cudaEventElapsedTime(&ms_tiled, t0, t1));
    CK(cudaMemcpy(h_tiled, d_tiled, bytes, cudaMemcpyDeviceToHost));

    int fail = 0;
    fail |= check("stencil_naive", h_naive, h_ref, N);
    fail |= check("stencil_tiled", h_tiled, h_ref, N);

    printf("\n  naive  %8.4f ms\n  tiled  %8.4f ms\n", ms_naive, ms_tiled);
    if (!fail && ms_tiled > 0.0f)
        printf("  tiled is %.2fx the naive version\n", ms_naive / ms_tiled);

    free(h_base); free(h_ref); free(h_naive); free(h_tiled);
    CK(cudaFree(d_base)); CK(cudaFree(d_naive)); CK(cudaFree(d_tiled));
    CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
    return fail;
}
