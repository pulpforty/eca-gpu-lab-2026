#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <chrono>
#include "image_processing_functions.h"

int main(int argc, char ** argv)
{
  if (argc < 2) {
    fprintf(stderr, "Usage: %s infile ...\n", argv[0]);
    return 1;
  }

  int nr_files;
  nr_files = argc - 1;

  for (int f = 1; f <= nr_files; f++) {
    // Read BMP.
    uint32_t xsize1, ysize1, bitsperpixel1;
    uint32_t xsize2, ysize2, bitsperpixel2;
    uint32_t xsize3, ysize3, bitsperpixel3;
    uint32_t xsize4, ysize4, bitsperpixel4;
    uint32_t xsize5, ysize5, bitsperpixel5;
    uint8_t threshold;

    uint8_t * frame1 = NULL;
    if (!readBMP(argv[f], &frame1, &xsize1, &ysize1, &bitsperpixel1)) {
      printf("Cannot read file %s\n", argv[f]);
      return 1;
    }
    printf("Processing file %s\n", argv[f]);

    uint32_t bytes2, bytes3;
    uint8_t * frame2, * frame3;

    // Set up a monotonic clock and per-image stage timings.
    using Clock = std::chrono::steady_clock;
    Clock::time_point stage_start;

    double greyscale_ms = 0.0;
    double convolution_ms = 0.0;
    double sobel_ms = 0.0;
    double overlay_ms = 0.0;

    if (bitsperpixel1 == 24) {
      xsize2 = xsize1;
      ysize2 = ysize1;
      bitsperpixel2 = 8;
      bytes2 = xsize2 * ysize2 * (bitsperpixel2 / 8);
      frame2 = (uint8_t *) malloc(bytes2);

      // Time CPU greyscale.
      stage_start = Clock::now();
      greyscale(frame1, xsize1, ysize1, bitsperpixel1, frame2);
      greyscale_ms = std::chrono::duration<double, std::milli>(
          Clock::now() - stage_start
      ).count();

      threshold = 128;
      xsize3 = xsize2;
      ysize3 = ysize2;
      bitsperpixel3 = bitsperpixel2;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);
      frame3 = (uint8_t *) malloc(bytes3);

      // Time CPU 3x3 convolution.
      stage_start = Clock::now();
      convolution(frame2, xsize2, ysize2, bitsperpixel2,
                  conv_avgxy3, 3, 3, frame3);
      convolution_ms = std::chrono::duration<double, std::milli>(
          Clock::now() - stage_start
      ).count();
    } else {
      xsize3 = xsize1;
      ysize3 = ysize1;
      bitsperpixel3 = bitsperpixel1;
      bytes3 = xsize3 * ysize3 * (bitsperpixel3 / 8);
      frame3 = (uint8_t *) malloc(bytes3);

      // Time CPU 5x5 convolution.
      stage_start = Clock::now();
      convolution(frame1, xsize1, ysize1, bitsperpixel1,
                  conv_gaussianblur5, 5, 5, frame3);
      convolution_ms = std::chrono::duration<double, std::milli>(
          Clock::now() - stage_start
      ).count();

      threshold = 10; // 10 for nasa bmp, 100 for small test images
    }

    xsize4 = xsize3;
    ysize4 = ysize3;
    bitsperpixel4 = bitsperpixel3;
    uint32_t const bytes4 = xsize4 * ysize4 * (bitsperpixel4 / 8);
    uint8_t * const frame4 = (uint8_t *) malloc(bytes4);

    // Time CPU Sobel.
    stage_start = Clock::now();
    sobel(frame3, xsize3, ysize3, bitsperpixel3, threshold, frame4);
    sobel_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - stage_start
    ).count();

    xsize5 = xsize4;
    ysize5 = ysize4;
    bitsperpixel5 = bitsperpixel4;
    uint32_t const bytes5 = xsize4 * ysize4 * (bitsperpixel4 / 8);
    uint8_t * const frame5 = (uint8_t *) malloc(bytes5);

    // Time CPU overlay.
    stage_start = Clock::now();
    overlay(frame3, xsize3, ysize3, bitsperpixel3,
            frame4, xsize4, ysize4, bitsperpixel4,
            0, 0, 0.3, frame5);
    overlay_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - stage_start
    ).count();

    printf("CPU greyscale:   %.6f ms\n", greyscale_ms);
    printf("CPU convolution: %.6f ms\n", convolution_ms);
    printf("CPU sobel:       %.6f ms\n", sobel_ms);
    printf("CPU overlay:     %.6f ms\n", overlay_ms);

    // Write BMP.
    // Greyscale images are also written as 24-bit BMPs.
    char outfile[200];
    const char *prefix = "out-";
    strcpy(outfile, prefix);
    strcpy(&outfile[strlen(prefix)], argv[f]);
    outfile[strlen(argv[f]) + strlen(prefix)] = '\0';
    (void) writeBMP(outfile, frame5, xsize5, ysize5, bitsperpixel5);
  }

  return 0;
}