# Embedded Computer Architecture - GPU Lab (2026)

GPU is one of the most popular platforms which are designed for speeding up applications on CPU. Unlike CPU, GPU can handle tremendous threads in parallel which can potentially bring a significant speed-up. In this lab, you will learn to how map sequential CPU programs on GPU via CUDA programming language.

## Setup requirements

We will use the university HPC cluster for the GPU assignment. You can login using your account number (e.g. 20177018) and corresponding password (Password is the one you use for your TU/e Email and TU/e VPN should be enabled). You would need to SSH into the server - "hpc.tue.nl". Windows users can use [MobaXterm](https://mobaxterm.mobatek.net/) for this, and create a session as shown :

<div align=center>
<img src="./docs/SSH.jpg" width="500">
</div>

Where you should replace the username with your own. 




Once you login, check if you have access to the GPU
```
sinfo 
```
You should see at least one GPU listed, such as :
```
PARTITION     AVAIL  TIMELIMIT  NODES  STATE NODELIST
tue.gpu1.q       up 5-00:00:00      1   mix- tue-gpua001
```

Then proceed to clone this Lab repository on your HPC account :

```
git clone https://gitlab.tue.nl/y.m.mehta/eca-gpu-lab-2026.git
```

## Run initial test

With that, you have the HPC and GPU access successfully. Now, you can run an initial test to see whether you are able to compile a CUDA module, execute and see results :

```
cd eca-gpu-lab-2026/test_your_setup
```

Then, launch an interactive GPU job in this way :
```
srun --partition=tue.gpu.q --gpus=1 --mem-per-gpu=4G --time=01:00:00 --pty bash
```
This is an easier way to test out your CUDA kernels because outputs are instantly visible and once launched, you can keep iteratively testing your codes quickly without having to worry about your jobs getting stuck in pending state. 

Load the required modules :

```
source source_modules.sh
```

Then we will compile and execute a trivial CUDA kernel :

```
nvcc -arch=sm_80 hello.cu -o ./hello
./hello
```

This program launches 16 blocks of 64 threads each, and the first thread of each block prints its block number. So, you will see 16 numbers as the output. 

However, if you keep re-executing the program multiple times (run "./hello"), you will see that the order of block numbers will change. This is a proof-of-concept of parallelism : Since all threads across all blocks are launched at the same time, the order in which their print message comes on the screen is not deterministic and keeps changing.

## Study Matrix Multiplication cookbook

Before you start the programming tasks, you are strongly recommended to read our [matrix multiplication cookbook](https://ecatue.gitlab.io/gpu2018/pages/Cookbook/matrix_multiplication_cuda.html) and understand the introduced optimization techniques. The contents in [matrix multiplication cookbook](https://ecatue.gitlab.io/gpu2018/pages/Cookbook/matrix_multiplication_cuda.html) will **possibly be treated in the final exam**. Note, you only need to read the material and do not clone the old codes. We provide new codes this year (in MatrixMultiplication folder), feel free to modify the codes and test different matrix sizes.



# Example - convlution1D

<div align=center>
<img src="./docs/ECA2021-conv1d.png" width="500">
</div>

<div align=center>
Fig 1: 1D Convolution.
</div>

Figure 1 demonstrates 1D convolution which consists of Input array, Mask array and Output array. Each output element is calculated with Mask and Input. For instance, Output[6] (r6) in this example is calculated by:

<div align=center>
r6  = i4 * m0 + i5 * m1 + i6 * m2 + i7*m3 + i8* m4 
</div>


Just like what we have discussed in 1D stencil example in the tutorial, the values outside input range (e.g. red boxes in Figure 1) will be set as 0. So, r0 is calculated by :


<div align=center>
r0  = 0 * m0 + 0 * m1 + i0 * m2 + i1*m3 + i2* m4
</div>

The following code listing is the C implementation of 1D convolution algorithm. It consists of two for loops, where the outer one indicates the output index and the inner loop is the computation part. The **if** statement in the inner loop is the boundary checker. If the input index (**In_start_point**) oversteps the input range, then no multiplication will be taken because we set the values outside range as 0.

```c++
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
```

## The 1D convolution: Naive CUDA implementation

1D convolution has many similarities with 1D stencil we introduced in the tutorial. In 1D stencil, r6 is calculated by : 

<div align=center>
r6  =  i0 + i1 +  i2 + i3 +  i4 
</div>


The only difference is that in 1D stencil, filter/mask values are **1**, so there is no need to store this constant value in an array. [1Dstencil.cu](./docs/1Dstencil.cu) provides the CUDA implementations. 

With 1D stencil implementation as a reference, we can quickly implement our Naive 1D convolution CUDA kernel. 

```c++
//float *in:  global memory pointer to input data array
//float *m:  global memory pointer to mask data array
//float *out:  global memory pointer to output data array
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
```

The above codes can be found in

```
./Conv/conv1d.cu
```

You can first run the provided [conv1d.cu](./Conv/conv1d.cu) through

```
sbatch run_conv1d.run 
```
Wait and open the corresponding slurm-[#]].out file.

```
C program time  : 26.8185 ms
Naive CUDA Kernel Execution time(without data transfer time) = 0.439475 ms
```

You can try with different MASK_WIDTH and DATA_SIZE then see how the gap between CPU and GPU changes. 





