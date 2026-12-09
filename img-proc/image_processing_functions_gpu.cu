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
    uint32_t const x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t const y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= xsize_in || y >= ysize_in) {
        return;
    }

    uint32_t const bytes_per_pixel = bitsperpixel_in / 8;
    uint32_t const pixel_index = y * xsize_in + x;
    uint32_t const input_offset = pixel_index * bytes_per_pixel;

    uint32_t sum = 0;
    for (uint32_t channel = 0; channel < bytes_per_pixel; channel++) {
        sum += frame_in[input_offset + channel];
    }

    frame_out[pixel_index] = sum / bytes_per_pixel; /* TODO: your code here */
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
    uint32_t const x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t const y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= xsize_in || y >= ysize_in) {
        return;
    }

    uint32_t const bytes_per_pixel = bitsperpixel_in / 8;
    uint32_t const pixel_index = y * xsize_in + x;

    for (uint32_t channel = 0; channel < bytes_per_pixel; channel++) {
        double result = 0.0;

        for (uint32_t ty = 0; ty < fysize; ty++) {
            for (uint32_t tx = 0; tx < fxsize; tx++) {
                uint32_t source_pixel = pixel_index;

                if (x + tx >= fxsize / 2 &&
                    x + tx - fxsize / 2 < xsize_in &&
                    y + ty >= fysize / 2 &&
                    y + ty - fysize / 2 < ysize_in) {
                    source_pixel =
                        (y + ty - fysize / 2) * xsize_in
                        + x + tx - fxsize / 2;
                }

                result += f[ty * fxsize + tx]
                    * frame_in[source_pixel * bytes_per_pixel + channel];
            }
        }

        uint32_t const output_offset =
            pixel_index * bytes_per_pixel + channel;

        if (result < 0.0) {
            frame_out[output_offset] = 0;
        } else if (result > 255.0) {
            frame_out[output_offset] = 255;
        } else {
            frame_out[output_offset] = static_cast<uint8_t>(result);
        }
    }
}
