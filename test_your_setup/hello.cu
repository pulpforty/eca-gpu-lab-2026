
/* hello.cu - does my CUDA setup work?
 *
 *     nvcc -arch=sm_80 -o hello 00_hello.cu 
 *     ./hello
 *
 * Each of the 16 blocks prints its own number.
 * Run it a few times - the order changes.
 */

#include <cstdio>

__global__ void start_order()
{
    if (threadIdx.x == 0)
    {
      printf("%d ", blockIdx.x);
    }
}

int main()
{
    start_order<<<16, 64>>>();
    cudaDeviceSynchronize();   /* without this, main() exits before the GPU prints */
    printf("\n");
    return 0;
}
