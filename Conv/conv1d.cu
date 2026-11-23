#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <iostream>
#include <cmath>

#include <chrono>// timer library

//feel free to change these parameters when you do experiments
//
// NOTE ON SIZE: this used to be 1024.  At that size the whole problem is
// about 5000 multiply-adds - a few microseconds of CPU work - while a single
// kernel launch costs 5-10 microseconds on its own.  The GPU could not win,
// and the reported speed-up was below 1.  Break-even is around 4000 elements;
// you need far more than that before the comparison says anything useful.
// Try dropping this back to 1024 yourself and watch the speed-up collapse.
#define DATA_SIZE (1 << 22)        // 4,194,304 - a multiple of BLOCK_SIZE
#define MASK_WIDTH 5 // we assune the mask width should be odd value, can be 3 5 7 for instance
#define BLOCK_SIZE 128


#define TEST_ROUNDS 100

__constant__ float mask_const[MASK_WIDTH];


void convolution_1D_host(float *in, float *m, float *out, int Mask_Width, int Width) {
    for(int i = 0; i<Width;i++){
        float Res = 0;
        int In_start_point = i - (Mask_Width/2);
        for (int j = 0; j < Mask_Width; j++) {
            if (In_start_point + j >= 0 && In_start_point + j < Width) {
                Res += in[In_start_point + j]*m[j];
            }
        }
        out[i] = Res;
    }
}

// Naive implementation
__global__ void convolution_1D_basic_kernel(float *in, float *m, float *out, int Mask_Width, int Width) {

    int gindex = threadIdx.x + blockIdx.x * blockDim.x;  //gloabl index

    int In_start_point = gindex - int(Mask_Width/2);//start index of input data
    float result = 0;
    for(int i = 0; i < Mask_Width ;i++){
        if( In_start_point + i >= 0   && In_start_point + i < Width ) { // boundary check
            result += in[In_start_point+i]*m[i];
        }
    }
    out[gindex] = result;
}


void initial(float *in){
    float LO = -1;
    float HI = 1;
    for (int i = 0; i < DATA_SIZE;i++){
        in[i] = LO + static_cast <float> (rand()) /( static_cast <float> (RAND_MAX/(HI-LO)));
    }
}
void initial_mask(float *mask){
    float LO = -1;
    float HI = 1;
    for (int i =0; i < MASK_WIDTH;i++){
        mask[i] = LO + static_cast <float> (rand()) /( static_cast <float> (RAND_MAX/(HI-LO)));
    }
}


/* These are filled by run_C() and read by run_Naive_CUDA() so the GPU result
 * can be checked against the CPU one.  The arrays are on the HEAP: at this
 * size they are 16 MB each and would blow the 8 MB default stack. */
static float *g_in = NULL, *g_mask = NULL, *g_ref = NULL;
static float  g_cpu_ms = 0.0f;


void run_C(){

    g_in   = (float *) malloc(sizeof(float) * DATA_SIZE);
    g_mask = (float *) malloc(sizeof(float) * MASK_WIDTH);
    g_ref  = (float *) malloc(sizeof(float) * DATA_SIZE);
    float *out = (float *) malloc(sizeof(float) * DATA_SIZE);
    if (!g_in || !g_mask || !g_ref || !out) { printf("out of memory\n"); exit(1); }

    initial(g_in);
    initial_mask(g_mask);      // NOT initial(): that writes DATA_SIZE floats
                               // into a MASK_WIDTH array

    float total = 0;
    double sink = 0;           // keeps the result live, see below
    for(int i=0; i<TEST_ROUNDS;i++){

        auto begin = std::chrono::high_resolution_clock::now();
        convolution_1D_host(g_in,g_mask,out,MASK_WIDTH,DATA_SIZE);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<float, std::milli> fp_ms = end - begin;

        total += fp_ms.count();

        // Without this the compiler can see that `out` is never read and
        // delete the call entirely.  The old version measured nothing but
        // the cost of reading the clock twice: ~2e-5 ms, which is why the
        // GPU appeared ~370x slower than the CPU.
        sink += out[i % DATA_SIZE];
    }

    memcpy(g_ref, out, sizeof(float) * DATA_SIZE);
    free(out);

    g_cpu_ms = total/TEST_ROUNDS;
    std::cout << "C program time  : " << g_cpu_ms << " ms " << std::endl;
    if (sink == 12345.6789) std::cout << "";   // never true; just keeps sink live
}


void run_Naive_CUDA(){

    float *out = (float *) malloc(sizeof(float) * DATA_SIZE);
    if (!out) { printf("out of memory\n"); exit(1); }

    float *d_in, *d_out, *d_mask;
    int size = sizeof(float) * DATA_SIZE;
    int size_mask = sizeof(float) * MASK_WIDTH;

    cudaMalloc( (void **) &d_in, size);
    cudaMalloc( (void **) &d_out, size);
    cudaMalloc( (void **) &d_mask, size_mask );

    // same input and mask the CPU used, so the results are comparable
    cudaMemcpy(d_in, g_in, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, g_mask, size_mask, cudaMemcpyHostToDevice);

    //create CUDA event to measure the execution time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // warm-up: the first launch in a process pays for CUDA context creation,
    // which is hundreds of milliseconds and has nothing to do with the kernel
    convolution_1D_basic_kernel<<< (DATA_SIZE+BLOCK_SIZE-1)/BLOCK_SIZE,BLOCK_SIZE>>>(d_in,d_mask,d_out,MASK_WIDTH,DATA_SIZE);
    cudaDeviceSynchronize();

    float total = 0;

    // do compuation on device(GPU)
    for (int i = 0;i < TEST_ROUNDS;i++ ){

        cudaEventRecord(start);

        convolution_1D_basic_kernel<<< (DATA_SIZE+BLOCK_SIZE-1)/BLOCK_SIZE,BLOCK_SIZE>>>(d_in,d_mask,d_out,MASK_WIDTH,DATA_SIZE);

        cudaEventRecord(stop);

        cudaEventSynchronize(stop);
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        total += milliseconds;

    }

    float gpu_ms = total/TEST_ROUNDS;
    std::cout << "Naive CUDA Kernel Execution time(without data transfer time) = " << gpu_ms << " ms"<< std::endl;

    // Copy result back to host (CPU)
    cudaMemcpy(out, d_out, size, cudaMemcpyDeviceToHost);

    //error check and report any possible GPU errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
    }

    // ---- correctness: the old version never checked this at all ----
    int bad = 0; int first = -1; float worst = 0.0f;
    for (int i = 0; i < DATA_SIZE; i++) {
        float d = fabsf(out[i] - g_ref[i]);
        if (d > worst) worst = d;
        if (d > 1e-3f) { if (first < 0) first = i; bad++; }
    }
    if (bad == 0) {
        std::cout << "Correctness     : PASS (max |diff| = " << worst << ")" << std::endl;
    } else {
        std::cout << "Correctness     : FAIL - " << bad << " of " << DATA_SIZE
                  << " elements differ, first at i=" << first
                  << " (cpu " << g_ref[first] << " vs gpu " << out[first] << ")" << std::endl;
    }

    if (gpu_ms > 0.0f)
        std::cout << "GPU Speed-up = " << g_cpu_ms / gpu_ms << std::endl;

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_mask);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    free(out);
}


int main() {
    std::cout << "DATA_SIZE = " << DATA_SIZE << ", MASK_WIDTH = " << MASK_WIDTH
              << ", BLOCK_SIZE = " << BLOCK_SIZE
              << ", averaged over " << TEST_ROUNDS << " rounds" << std::endl << std::endl;
    run_C();
    run_Naive_CUDA();

    free(g_in); free(g_mask); free(g_ref);
    return 0;
}
