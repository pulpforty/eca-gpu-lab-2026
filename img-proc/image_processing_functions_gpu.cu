/* ============================================================
 * Task 2 : the two GPU kernels - YOUR WORK GOES HERE
 * ============================================================
 *
 * Both kernels must produce output BYTE-IDENTICAL to the CPU versions in
 * image_processing_functions.cpp. Read those first: they define what
 * correct means, including the details you would not guess.
 *
 * Verify with compare_bmp.py, which compares your output image with the
 * CPU's - see "Build, run and verify" in the README.
 */

#include "image_processing_functions_gpu.h"


/* ---------------------------------------------------------------------
 * greyscale_gpu
 *
 * Collapse each pixel's colour channels into one 8-bit grey value by
 * averaging them, exactly as greyscale() in the CPU reference does.
 * The input has bitsperpixel_in/8 bytes per pixel (3 for a 24-bit
 * image); the output has exactly 1.
 *
 * This is a POINTWISE operation: each output pixel depends only on the
 * one input pixel at the same position. No neighbours are involved.
 * ------------------------------------------------------------------- */
__global__ void greyscale_gpu(uint8_t const * const frame_in,
                              uint32_t const xsize_in,
                              uint32_t const ysize_in,
                              uint32_t const bitsperpixel_in,
                              uint8_t * const frame_out)
{
    /* TODO: your code here */
}


/* ---------------------------------------------------------------------
 * convolution_gpu
 *
 * Replace each pixel with a weighted sum of its fxsize x fysize
 * neighbourhood, with the weights in f. Unlike greyscale this is a
 * NEIGHBOURHOOD operation: every output pixel reads many input pixels.
 *
 * Match convolution() in the CPU reference exactly - including what it
 * does when the filter hangs off the edge of the image, the type it
 * accumulates in, and how it stores the result in a uint8_t. If you get
 * any of these wrong, compare_bmp.py will show it.
 *
 * A note on the name: what this computes is strictly a CROSS-CORRELATION,
 * not a convolution - a true convolution flips the filter in both axes.
 * For the symmetric filters used here the two are identical, which is why
 * the distinction is usually ignored. Match the CPU code.
 * ------------------------------------------------------------------- */
__global__ void convolution_gpu(uint8_t const * const frame_in,
                                uint32_t const xsize_in,
                                uint32_t const ysize_in,
                                uint32_t const bitsperpixel_in,
                                double const * const f,
                                uint32_t const fxsize,
                                uint32_t const fysize,
                                uint8_t * const frame_out)
{
    /* TODO: your code here */
}
