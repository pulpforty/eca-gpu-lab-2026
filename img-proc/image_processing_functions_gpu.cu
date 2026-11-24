/* ============================================================
 * Task 2 : the two GPU kernels - YOUR WORK GOES HERE
 * ============================================================
 *
 * Both kernels must produce output BYTE-IDENTICAL to the CPU versions in
 * image_processing_functions.cpp. Read those first: they define what
 * correct means, including the details you would not guess.
 *
 * Verify with:   python3 compare_bmp.py <image.bmp>
 */

#include "image_processing_functions_gpu.h"


/* ---------------------------------------------------------------------
 * greyscale_gpu
 *
 * Collapse each pixel's colour channels into one 8-bit grey value by
 * averaging them. The input has bitsperpixel_in/8 bytes per pixel
 * (3 for a 24-bit image); the output has exactly 1.
 *
 * Note this is a POINTWISE operation: each output pixel depends only on
 * the one input pixel at the same position. No neighbours are involved.
 *
 * Indexing: the image is stored row-major and flat, so the byte b of the
 * pixel at (x, y) is at
 *
 *     frame_in[(y * xsize_in + x) * bytes + b]
 *
 * and the output pixel at (x, y) is at
 *
 *     frame_out[y * xsize_in + x]
 *
 * The strides differ because the input has `bytes` bytes per pixel and the
 * output has one. Forgetting the `* bytes + b` on the input is the most
 * common mistake here and it produces an image that is wrong almost
 * everywhere.
 *
 * Watch the division: the CPU version sums all the channels and divides
 * ONCE at the end. Dividing inside the loop truncates every term and gives
 * different answers.
 *
 * Your grid will cover more pixels than the image has. Threads outside the
 * image must return before touching memory.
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
 * neighbourhood, with weights from f. Unlike greyscale this is a
 * NEIGHBOURHOOD operation: every output pixel reads many input pixels.
 *
 *     out(x,y) = sum over i,j of  f[i*fxsize + j] * in(x - fxsize/2 + j,
 *                                                      y - fysize/2 + i)
 *
 * THE BORDER RULE. When the filter hangs off the edge of the image, this
 * lab does NOT zero-pad and does NOT clamp. It substitutes the CENTRE
 * pixel - the pixel being computed - in place of the missing neighbour.
 * Read the else-branch of convolution() in image_processing_functions.cpp
 * and match it exactly, or every border pixel will differ from the CPU.
 *
 * ACCUMULATOR TYPE. The weights are doubles and may be negative or sum to
 * less than one. Accumulate in a double. An integer accumulator truncates
 * every partial sum and the result drifts.
 *
 * CLIPPING. The result must be clipped into [0, 255] before it is stored
 * in a uint8_t, exactly as the CPU version does.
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
