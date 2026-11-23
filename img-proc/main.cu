/* main.cu - GPU driver for the ECA image-processing lab
 *
 * CORRECTED SKELETON.  Changes vs. the version shipped in eca-gpu2022:
 *   (1) Restored the 6 missing declarations (xsize4/5, ysize4/5, bitsperpixel4/5)
 *       and the missing `threshold` declaration.  Without these the file does
 *       not compile at all.
 *   (2) Added CUDA_CHECK / CUDA_CHECK_KERNEL error checking.
 *   (3) Freed all host and device allocations (the original leaked every
 *       buffer, every iteration, for all 13 test images).
 *   (4) Hoisted d_filter out of the if/else so it can be freed.
 *   (5) cudaMemset on the device output buffers so that, before the kernels
 *       are written, the program produces a deterministic black image instead
 *       of uninitialised garbage.
 *
 * STILL YOUR JOB (marked TODO below):
 *   - write greyscale_gpu and convolution_gpu in image_processing_functions_gpu.cu
 *   - choose the launch configuration and uncomment the two launches
 *   - add cudaEvent timing around the kernels
 */

#include "image_processing_functions.h"
#include "image_processing_functions_gpu.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <cuda_runtime.h>

/*

    //create CUDA event to measure the execution time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

cudaEventRecord(start);

convolution_1D_basic_kernel<<< (DATA_SIZE+BLOCK_SIZE-1)/BLOCK_SIZE,BLOCK_SIZE>>>(d_in,d_mask,d_out,MASK_WIDTH,DATA_SIZE);

cudaDeviceSynchronize();

cudaEventRecord(stop);

cudaEventSynchronize(stop);
float milliseconds = 0;
cudaEventElapsedTime(&milliseconds, start, stop);
total += milliseconds;

*/



/* ------------------------------------------------------------------ */
/* Error checking.                                                     */
/* Every CUDA runtime call returns a status code.  Ignoring it is the  */
/* single most common reason a student's kernel "silently does         */
/* nothing": the launch failed, nobody looked, and the output buffer   */
/* still holds whatever was there before.                              */
/* ------------------------------------------------------------------ */
#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t _e = (call);                                                  \
    if (_e != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error at %s:%d -> %s\n",                          \
              __FILE__, __LINE__, cudaGetErrorString(_e));                    \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

/* Kernel launches do NOT return a status code, so they need their own
 * check.  cudaGetLastError() catches launch-configuration failures
 * (e.g. too many threads per block); cudaDeviceSynchronize() waits for
 * the kernel and catches run-time failures (e.g. out-of-bounds access).
 * Call this right after every <<<>>> launch while developing. */
#define CUDA_CHECK_KERNEL()                                                   \
  do {                                                                        \
    CUDA_CHECK(cudaGetLastError());                                           \
    CUDA_CHECK(cudaDeviceSynchronize());                                      \
  } while (0)


int gpu_run(int argc, char ** argv)
{
  int nr_files = argc - 1;
  
  float total_greyscale = 0.0;
  float total_conv = 0.0;
  
  for (int f = 1; f <= nr_files; f++) {
    /* ---- image metadata ------------------------------------------ */
    uint32_t xsize1, ysize1, bitsperpixel1;   /* as read from the BMP      */
    uint32_t xsize2, ysize2, bitsperpixel2;   /* after greyscale           */
    uint32_t xsize3, ysize3, bitsperpixel3;   /* after convolution         */
    uint32_t xsize4, ysize4, bitsperpixel4;   /* after sobel   (RESTORED)  */
    uint32_t xsize5, ysize5, bitsperpixel5;   /* after overlay (RESTORED)  */
    uint8_t  threshold = 0;                   /* sobel threshold (RESTORED)*/

    /* ---- read the input image ------------------------------------ */
    uint8_t * h_frame1 = NULL;
    uint32_t bytes1 = readBMP(argv[f], &h_frame1, &xsize1, &ysize1, &bitsperpixel1);
    printf("Processing image %s\n", argv[f]);
    if (bytes1 == 0) {
      printf("Error: Cannot read file %s\n", argv[f]);
      free(h_frame1);
      return 1;
    }

    uint32_t  bytes2 = 0, bytes3 = 0;
    uint8_t * h_frame3 = NULL;
    /* Initialise to NULL so the cleanup at the bottom is unconditional.
     * cudaFree(NULL) and free(NULL) are both defined no-ops. */
    uint8_t * d_frame1 = NULL, * d_frame2 = NULL, * d_frame3 = NULL;
    double  * d_filter = NULL;

    /* ---- upload the input image to the GPU ------------------------ */
    CUDA_CHECK(cudaMalloc((void **) &d_frame1, bytes1));
    CUDA_CHECK(cudaMemcpy(d_frame1, h_frame1, bytes1, cudaMemcpyHostToDevice));

    if (bitsperpixel1 == 24) {
      /* ===== COLOUR PATH: greyscale -> 3x3 box blur ================= */
      xsize2 = xsize1;
      ysize2 = ysize1;
      bitsperpixel2 = 8;
      bytes2 = xsize2 * ysize2 * (bitsperpixel2 / 8);

      CUDA_CHECK(cudaMalloc((void **) &d_frame2, bytes2));
      CUDA_CHECK(cudaMemset(d_frame2, 0, bytes2));

      /* TODO(1): launch your greyscale kernel here.
       *   greyscale_gpu<<< grid, block >>>(d_frame1, xsize1, ysize1,
       *                                    bitsperpixel1, d_frame2);
       *   CUDA_CHECK_KERNEL();
       * Think about: one thread per output pixel?  What grid/block shape
       * gives you coalesced reads of the 3-byte BGR input? */
      
      dim3 block(16, 16);
      dim3 grid( (xsize1 + block.x - 1)/block.x , (ysize1 + block.y - 1)/block.y );
      
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      cudaEventRecord(start);  
      
      greyscale_gpu<<<grid, block>>>(d_frame1, xsize1, ysize1, bitsperpixel1, d_frame2);
      
      CUDA_CHECK_KERNEL();
      
      cudaDeviceSynchronize();
      
      cudaEventRecord(stop);
      
      cudaEventSynchronize(stop);
      float milliseconds = 0;
      cudaEventElapsedTime(&milliseconds, start, stop);
      total_greyscale += milliseconds;
      
      //printf("GPU Greyscale took %f milliseconds\n", total);
      
      
      xsize3 = xsize2;
      ysize3 = ysize2;
      bitsperpixel3 = bitsperpixel2;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);

      h_frame3 = (uint8_t *) malloc(bytes3);
      CUDA_CHECK(cudaMalloc((void **) &d_frame3, bytes3));
      CUDA_CHECK(cudaMemset(d_frame3, 0, bytes3));

      CUDA_CHECK(cudaMalloc((void **) &d_filter, 3 * 3 * sizeof(double)));
      CUDA_CHECK(cudaMemcpy(d_filter, conv_avgxy3, 3 * 3 * sizeof(double),
                            cudaMemcpyHostToDevice));

      /* TODO(2): launch your convolution kernel here.
       *   convolution_gpu<<< grid, block >>>(d_frame2, xsize2, ysize2,
       *                                      bitsperpixel2, d_filter, 3, 3,
       *                                      d_frame3);
       *   CUDA_CHECK_KERNEL(); */
       
      
      dim3 block2(16, 16);
      dim3 grid2( (xsize2 + block2.x - 1)/block2.x , (ysize2 + block2.y - 1)/block2.y );
      
      //cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      cudaEventRecord(start); 
      
      convolution_gpu<<<grid2, block2>>>(d_frame2, xsize2, ysize2, bitsperpixel2, d_filter, 3, 3, d_frame3);
      
      CUDA_CHECK_KERNEL();
      
      cudaDeviceSynchronize();
      
      cudaEventRecord(stop);
      
      cudaEventSynchronize(stop);
      milliseconds = 0;
      cudaEventElapsedTime(&milliseconds, start, stop);
      total_conv += milliseconds;
            
      CUDA_CHECK(cudaMemcpy(h_frame3, d_frame3, bytes3, cudaMemcpyDeviceToHost));

      threshold = 128;   /* matches main.cpp for 24-bit input */

    } else {
      /* ===== GREYSCALE PATH: 5x5 gaussian blur ===================== */
      xsize3 = xsize1;
      ysize3 = ysize1;
      bitsperpixel3 = bitsperpixel1;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);

      h_frame3 = (uint8_t *) malloc(bytes3);
      CUDA_CHECK(cudaMalloc((void **) &d_frame3, bytes3));
      CUDA_CHECK(cudaMemset(d_frame3, 0, bytes3));

      CUDA_CHECK(cudaMalloc((void **) &d_filter, 5 * 5 * sizeof(double)));
      CUDA_CHECK(cudaMemcpy(d_filter, conv_gaussianblur5, 5 * 5 * sizeof(double),
                            cudaMemcpyHostToDevice));

      /* TODO(3): launch your convolution kernel here.
       *   convolution_gpu<<< grid, block >>>(d_frame1, xsize1, ysize1,
       *                                      bitsperpixel1, d_filter, 5, 5,
       *                                      d_frame3);
       *   CUDA_CHECK_KERNEL(); */
      
      dim3 block3(16, 16);
      dim3 grid3( (xsize3 + block3.x - 1)/block3.x , (ysize3 + block3.y - 1)/block3.y );
     
      cudaEvent_t start, stop;
      cudaEventCreate(&start);
      cudaEventCreate(&stop);
      cudaEventRecord(start);  
      
      convolution_gpu<<<grid3, block3>>>(d_frame1, xsize3, ysize3, bitsperpixel3, d_filter, 5, 5, d_frame3);
      
      CUDA_CHECK_KERNEL();
      
      cudaDeviceSynchronize();
      
      cudaEventRecord(stop);
      
      cudaEventSynchronize(stop);
      float milliseconds = 0;
      cudaEventElapsedTime(&milliseconds, start, stop);
      total_conv += milliseconds;

      CUDA_CHECK(cudaMemcpy(h_frame3, d_frame3, bytes3, cudaMemcpyDeviceToHost));

      threshold = 10;    /* 10 for the NASA bmps, 100 for small test images */
    }

    /* ===== these two stages stay on the CPU ======================== */
    /* This is deliberate, and it is the point of the whole exercise:
     * however fast you make the two GPU kernels, sobel and overlay are
     * still serial CPU work, so the END-TO-END speed-up is bounded.
     * Measure both kernel speed-up and program speed-up and compare. */
    xsize4 = xsize3;
    ysize4 = ysize3;
    bitsperpixel4 = bitsperpixel3;
    uint32_t const bytes4 = xsize4 * ysize4 * (bitsperpixel4 / 8);
    uint8_t * const frame4 = (uint8_t *) malloc(bytes4);
    sobel(h_frame3, xsize3, ysize3, bitsperpixel3, threshold, frame4);

    xsize5 = xsize4;
    ysize5 = ysize4;
    bitsperpixel5 = bitsperpixel4;
    uint32_t const bytes5 = xsize4 * ysize4 * (bitsperpixel4 / 8);
    uint8_t * const frame5 = (uint8_t *) malloc(bytes5);
    overlay(h_frame3, xsize3, ysize3, bitsperpixel3,
            frame4, xsize4, ysize4, bitsperpixel4,
            0, 0, 0.3, frame5);  /* 0.3 for nasa bmp, 0.7 for small images */

    /* ---- write the result ----------------------------------------- */
    char outfile[200];
    const char *prefix = "out-gpu-";
    strcpy(outfile, prefix);
    strcpy(&outfile[strlen(prefix)], argv[f]);
    outfile[strlen(argv[f]) + strlen(prefix)] = '\0';
    (void) writeBMP(outfile, frame5, xsize5, ysize5, bitsperpixel5);

    /* ---- cleanup (the original did none of this) ------------------- */
    CUDA_CHECK(cudaFree(d_frame1));
    CUDA_CHECK(cudaFree(d_frame2));
    CUDA_CHECK(cudaFree(d_frame3));
    CUDA_CHECK(cudaFree(d_filter));
    free(h_frame1);
    free(h_frame3);
    free(frame4);
    free(frame5);
  }
  
  printf("Greyscale GPU time = %f ms, Convolution GPU time = %f ms\n", total_greyscale, total_conv);
  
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
