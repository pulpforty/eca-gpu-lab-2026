#pragma once

/* <stdint.h> must be included explicitly for uint8_t / uint32_t below.
 * In 2022 this header got away without it because <cuda_runtime.h> pulled
 * it in transitively; on current toolchains it does not, and the build
 * fails with "identifier uint8_t is undefined". */
#include <stdint.h>
#include <cuda_runtime.h>
#include <iostream>

/* ---- the kernels you implement in image_processing_functions_gpu.cu ---- */

__global__ void greyscale_gpu(uint8_t const * const frame_in,
                              uint32_t const xsize_in,
                              uint32_t const ysize_in,
                              uint32_t const bitsperpixel_in,
                              uint8_t * const frame_out);

__global__ void convolution_gpu(uint8_t const * const frame_in,
                                uint32_t const xsize_in,
                                uint32_t const ysize_in,
                                uint32_t const bitsperpixel_in,
                                double const * const f,
                                uint32_t const fxsize,
                                uint32_t const fysize,
                                uint8_t * const frame_out);
