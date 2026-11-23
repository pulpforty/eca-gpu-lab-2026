#include "image_processing_functions_gpu.h"

__global__ void greyscale_gpu(uint8_t const * const frame_in, uint32_t const xsize_in, uint32_t const ysize_in, uint32_t const bitsperpixel_in,
                      uint8_t * const frame_out)
                      
{

  // frame_in, xsize_in, ysize_in, bitsperpixel_in, frame_out
  
  uint32_t x = threadIdx.x + blockDim.x*blockIdx.x;
  uint32_t y = threadIdx.y + blockDim.y*blockIdx.y;
  
  if (x >= xsize_in || y >= ysize_in)
  {
    return;
  }
  
  uint32_t s = 0.0f;
  
  uint32_t bytes = bitsperpixel_in/8;
  
  for(int b = 0; b < bytes; b++)
  {
    s += frame_in[(y*xsize_in + x)*bytes + b];
  }
  
  frame_out[y*xsize_in + x] = s/bytes;
  return;
  

}



__global__ void convolution_gpu(uint8_t const * const frame_in, uint32_t const xsize_in, uint32_t const ysize_in, uint32_t const bitsperpixel_in,
                        double const * const f, uint32_t const fxsize, uint32_t const fysize, uint8_t * const frame_out)
{
  
  uint32_t x = threadIdx.x + blockDim.x*blockIdx.x;
  uint32_t y = threadIdx.y + blockDim.y*blockIdx.y;
  
  if (x >= xsize_in || y >= ysize_in)
  {
    return;
  }
  
  double s = 0.0;
  
  for(int i = 0; i < fysize; i++)
  {
  
    for(int j = 0; j < fxsize; j++)
    {
    
      int fi_x = x - (fxsize/2) + j;
      int fi_y = y - (fysize/2) + i;
      
      if (fi_x < 0 || fi_x >= xsize_in || fi_y < 0 || fi_y >= ysize_in)
      {
        s += f[(i*fxsize + j)]*frame_in[(y*xsize_in + x)];
      }
      else
      {
        s += f[(i*fxsize + j)]*frame_in[(fi_y*xsize_in + fi_x)];
      }
      
    }
  
  }
  
  if (s < 0)
  {
    frame_out[(y*xsize_in + x)] = 0.0;
  }
  else
  {
    if (s > 255.0)
    {
      frame_out[(y*xsize_in + x)] = 255.0;
    }
    else
    {
      frame_out[(y*xsize_in + x)] = s; 
    }  
  }
  
  return;
    
}