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





