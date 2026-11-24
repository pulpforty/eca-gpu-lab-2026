/* ============================================================
 * Task 2 : Image processing kernels - GPU driver
 * ============================================================
 *
 * This file compiles and runs as given. It produces a WRONG image, because
 * the two GPU kernels are never launched. Your job is the four TODOs.
 *
 * The pipeline has five stages. Only stages 2 and 3 move to the GPU:
 *
 *   stage  what                      produced by        lives in
 *   -----  ------------------------  -----------------  -------------------
 *     1    the input image           readBMP            d_frame1 / h_frame1
 *     2    greyscale (24-bit only)   greyscale_gpu      d_frame2
 *     3    blurred greyscale         convolution_gpu    d_frame3 -> h_frame3
 *     4    edge mask                 sobel      (CPU)   frame4
 *     5    edges over the image      overlay    (CPU)   frame5
 *
 * There is deliberately no d_frame4 or d_frame5: stages 4 and 5 stay on the
 * CPU. Stage 3 is the hand-off point, which is why h_frame3 is copied back.
 *
 * The two bit depths take different routes:
 *
 *   24-bit:  1 --greyscale--> 2 --convolution 3x3--> 3
 *    8-bit:  1 -----------convolution 5x5-----------> 3     (no stage 2)
 *
 * An 8-bit image is already greyscale, so it skips stage 2 entirely and
 * d_frame2 is never allocated.
 *
 * Build:   make cuda
 * Run:     ./gpu.app test-images/skylab_nasa_big.bmp
 * Check:   python3 compare_bmp.py test-images/skylab_nasa_big.bmp
 */

#include "image_processing_functions.h"
#include "image_processing_functions_gpu.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* Every CUDA call returns a status and almost nobody checks it. Wrap them.
 * A silent cudaMalloc failure turns into a wrong image 200 lines later. */
#define CUDA_CHECK(call) do {                                              \
    cudaError_t _e = (call);                                               \
    if (_e != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d -> %s\n",                     \
                __FILE__, __LINE__, cudaGetErrorString(_e));               \
        exit(EXIT_FAILURE);                                                \
    }                                                                      \
} while (0)

/* A kernel launch does NOT return an error code. Two separate things can
 * go wrong and they need two separate checks:
 *   cudaGetLastError()      - the launch configuration was rejected
 *                             (e.g. more than 1024 threads per block)
 *   cudaDeviceSynchronize() - the kernel itself failed while running
 *                             (e.g. an illegal memory access)             */
#define CUDA_CHECK_KERNEL() do {                                           \
    CUDA_CHECK(cudaGetLastError());                                        \
    CUDA_CHECK(cudaDeviceSynchronize());                                   \
} while (0)


int gpu_run(int argc, char ** argv)
{
  int nr_files = argc - 1;

  for (int f = 1; f <= nr_files; f++) {

    uint32_t xsize1, ysize1, bitsperpixel1;
    uint32_t xsize2, ysize2, bitsperpixel2;
    uint32_t xsize3, ysize3, bitsperpixel3;
    uint32_t xsize4, ysize4, bitsperpixel4;
    uint32_t xsize5, ysize5, bitsperpixel5;
    uint8_t  threshold;

    /* ---- stage 1 : read the image onto the host ---- */
    uint8_t * h_frame1 = NULL;
    uint32_t bytes1 = readBMP(argv[f], &h_frame1, &xsize1, &ysize1, &bitsperpixel1);
    if (bytes1 == 0) {
      printf("Error: cannot read file %s\n", argv[f]);
      return 1;
    }
    printf("Processing image %s\n", argv[f]);

    uint32_t bytes2 = 0, bytes3 = 0;
    uint8_t * h_frame3 = NULL;
    uint8_t * d_frame1 = NULL, * d_frame2 = NULL, * d_frame3 = NULL;
    double  * d_filter = NULL;

    /* ---- copy the image to the device ---- */
    CUDA_CHECK(cudaMalloc((void **) &d_frame1, bytes1));
    CUDA_CHECK(cudaMemcpy(d_frame1, h_frame1, bytes1, cudaMemcpyHostToDevice));

    if (bitsperpixel1 == 24) {
      /* ================= the 24-bit route ================= */
      xsize2 = xsize1;  ysize2 = ysize1;  bitsperpixel2 = 8;
      bytes2 = xsize2 * ysize2 * (bitsperpixel2 / 8);
      CUDA_CHECK(cudaMalloc((void **) &d_frame2, bytes2));
      CUDA_CHECK(cudaMemset(d_frame2, 0, bytes2));

      /* ---------------- TODO 1 : launch greyscale_gpu ----------------
       *
       * One thread per OUTPUT pixel. The output is xsize2 x ysize2, so you
       * need a 2D grid that covers at least that many pixels.
       *
       *   dim3 block(bx, by);        // threads per block, bx*by <= 1024
       *   dim3 grid(gx, gy);         // enough blocks to cover the image
       *
       * dim3 is a CUDA struct holding three unsigned ints (x, y, z), each
       * defaulting to 1. dim3 block(32, 8) means 32 threads across and 8
       * down: 256 threads in one block, arranged as a 2D tile.
       *
       * Use CEILING division for the grid, or the right-hand column and
       * bottom row of the image never get a thread:
       *     gx = (xsize2 + bx - 1) / bx;
       *
       * That also means some threads fall outside the image, which is why
       * your kernel needs a bounds check.
       *
       * Then:  greyscale_gpu<<<grid, block>>>(d_frame1, xsize1, ysize1,
       *                                       bitsperpixel1, d_frame2);
       */

      CUDA_CHECK_KERNEL();

      xsize3 = xsize2;  ysize3 = ysize2;  bitsperpixel3 = bitsperpixel2;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);
      h_frame3 = (uint8_t *) malloc(bytes3);
      CUDA_CHECK(cudaMalloc((void **) &d_frame3, bytes3));
      CUDA_CHECK(cudaMemset(d_frame3, 0, bytes3));

      CUDA_CHECK(cudaMalloc((void **) &d_filter, 3 * 3 * sizeof(double)));
      CUDA_CHECK(cudaMemcpy(d_filter, conv_avgxy3, 3 * 3 * sizeof(double),
                            cudaMemcpyHostToDevice));

      /* ---------------- TODO 2 : launch convolution_gpu ----------------
       *
       * Note the INPUT here is d_frame2 (the greyscale image you just
       * produced), not d_frame1. Filter is 3x3.
       *
       *   convolution_gpu<<<grid, block>>>(d_frame2, xsize2, ysize2,
       *                                    bitsperpixel2, d_filter, 3, 3,
       *                                    d_frame3);
       */

      CUDA_CHECK_KERNEL();

      CUDA_CHECK(cudaMemcpy(h_frame3, d_frame3, bytes3, cudaMemcpyDeviceToHost));
      threshold = 128;

    } else {
      /* ================= the 8-bit route ================= */
      xsize3 = xsize1;  ysize3 = ysize1;  bitsperpixel3 = bitsperpixel1;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);
      h_frame3 = (uint8_t *) malloc(bytes3);
      CUDA_CHECK(cudaMalloc((void **) &d_frame3, bytes3));
      CUDA_CHECK(cudaMemset(d_frame3, 0, bytes3));

      CUDA_CHECK(cudaMalloc((void **) &d_filter, 5 * 5 * sizeof(double)));
      CUDA_CHECK(cudaMemcpy(d_filter, conv_gaussianblur5, 5 * 5 * sizeof(double),
                            cudaMemcpyHostToDevice));

      /* ---------------- TODO 3 : launch convolution_gpu ----------------
       *
       * Same kernel as TODO 2, but the input is d_frame1 (the image is
       * already greyscale, so there was no stage 2) and the filter is 5x5.
       *
       *   convolution_gpu<<<grid, block>>>(d_frame1, xsize1, ysize1,
       *                                    bitsperpixel1, d_filter, 5, 5,
       *                                    d_frame3);
       */

      CUDA_CHECK_KERNEL();

      CUDA_CHECK(cudaMemcpy(h_frame3, d_frame3, bytes3, cudaMemcpyDeviceToHost));
      threshold = 10;
    }

    /* ---------------- TODO 4 : time the two kernels ----------------
     *
     * Your report needs the GPU time for greyscale_gpu and convolution_gpu
     * separately, so that you can compare them against the CPU versions.
     *
     * Use CUDA events, not the host clock: a kernel launch is asynchronous,
     * so a host timer around a launch measures how long it took to ASK the
     * GPU to do the work, not how long the work took. Conv/conv1d.cu has a
     * worked example.
     *
     * Two things that will give you wrong numbers:
     *   - timing a cudaMemcpy along with the kernel. Decide what you are
     *     measuring and bracket exactly that.
     *   - timing the first launch. The first CUDA call in a process pays
     *     for context creation, which can be hundreds of milliseconds.
     *     Launch once untimed as a warm-up, then time the second launch.
     */

    /* ---- stage 4 : sobel, on the CPU ---- */
    xsize4 = xsize3;  ysize4 = ysize3;  bitsperpixel4 = bitsperpixel3;
    uint32_t const bytes4 = xsize4 * ysize4 * (bitsperpixel4 / 8);
    uint8_t * const frame4 = (uint8_t *) malloc(bytes4);
    sobel(h_frame3, xsize3, ysize3, bitsperpixel3, threshold, frame4);

    /* ---- stage 5 : overlay, on the CPU ---- */
    xsize5 = xsize4;  ysize5 = ysize4;  bitsperpixel5 = bitsperpixel4;
    uint32_t const bytes5 = xsize5 * ysize5 * (bitsperpixel5 / 8);
    uint8_t * const frame5 = (uint8_t *) malloc(bytes5);
    overlay(h_frame3, xsize3, ysize3, bitsperpixel3,
            frame4, xsize4, ysize4, bitsperpixel4, 0, 0, 0.3, frame5);

    /* ---- write the result ---- */
    char outfile[200];
    const char *prefix = "out-gpu-";
    strcpy(outfile, prefix);
    strcpy(&outfile[strlen(prefix)], argv[f]);
    outfile[strlen(argv[f]) + strlen(prefix)] = '\0';
    (void) writeBMP(outfile, frame5, xsize5, ysize5, bitsperpixel5);

    /* ---- release everything ---- */
    free(h_frame1);
    free(h_frame3);
    free(frame4);
    free(frame5);
    CUDA_CHECK(cudaFree(d_frame1));
    if (d_frame2) CUDA_CHECK(cudaFree(d_frame2));
    CUDA_CHECK(cudaFree(d_frame3));
    CUDA_CHECK(cudaFree(d_filter));
  }
  return 0;
}


int main(int argc, char ** argv)
{
  if (argc < 2) {
    fprintf(stderr, "Usage: %s infile ...\n", argv[0]);
    return 1;
  }
  return gpu_run(argc, argv);
}
