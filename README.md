# Embedded Computer Architecture - GPU Lab (2026)

GPU is one of the most popular platforms which are designed for speeding up applications on CPU. Unlike CPU, GPU can handle tremendous threads in parallel which can potentially bring a significant speed-up. In this lab, you will learn to how map sequential CPU programs on GPU via CUDA programming language.

## Setup requirements

We will use the university HPC cluster for the GPU assignment. You can login using your account number, the one you use for your windows laptop login (e.g. 20177018) and corresponding password (Password is the one you use for your TU/e Email and TU/e VPN should be enabled). You would need to SSH into the server - "hpc.tue.nl". Windows users can use [MobaXterm](https://mobaxterm.mobatek.net/) for this, and create a session as shown :

<div align=center>
<img src="./docs/SSH.jpg" width="500">
</div>

Where you should replace the username with your own. 




Once you login, check if you have access to the GPU
```
sinfo 
```
You should see the course partition listed :
```
PARTITION          AVAIL  TIMELIMIT  NODES  STATE NODELIST
edu-5SIA0.gpu.q       up      10:00      1   idle elec-gpua001
```
`edu-5SIA0.gpu.q` is reserved for this course: 7 GPUs on one node, with a
**10 minute maximum walltime** per job. Everything in this lab runs in well
under a minute, so 10 minutes is ample — but it does mean you cannot hold a
GPU open for an hour while you think. See the workflow below.

Then proceed to clone this Lab repository on your HPC account :

```
git clone https://gitlab.tue.nl/y.m.mehta/eca-gpu-lab-2026.git
```

## Run initial test

With that, you have the HPC and GPU access successfully. Now, you can run an initial test to see whether you are able to compile a CUDA module, execute and see results :

```
cd eca-gpu-lab-2026/test_your_setup
```

### How to work: compile on the login node, run in a batch job

**`nvcc` does not need a GPU.** It compiles device code ahead of time; a GPU
is only needed when the program actually runs. So compile on the login node,
where there is no queue and no walltime limit, and send only the run to the
cluster. A compile error then costs you nothing but a few seconds.

On the **login node**:

```
source source_modules.sh
nvcc -arch=sm_75 hello.cu -o ./hello
```
Make sure to not run "-o ./hello.cu" else you will replace the code with the executable.
The GPUs on this partition are NVIDIA RTX 2080 Ti cards, which are compute
capability 7.5 — so every `nvcc` command in this lab uses `-arch=sm_75`.
Building for the wrong architecture does not merely run slowly, it fails at
launch with `no kernel image is available for execution on the device`.

Then run it as a batch job. The job loads the modules too — your program is
linked against the GCC module's C++ runtime and needs it to *run*, not only
to compile. Leave that out and you get
`version 'GLIBCXX_3.4.32' not found`:

```
sbatch --partition=edu-5SIA0.gpu.q --gpus=1 --mem=4G --time=00:05:00 \
       --output=logs/slurm-%j.out \
       --wrap="source ./source_modules.sh && ./hello"
cat logs/slurm-<jobid>.out
```

For a quick check you can also take a short interactive session, but note the
**10 minute cap** — this is deliberate, so that nobody holds a GPU idle while
150 of you are working:

```
srun --partition=edu-5SIA0.gpu.q --gpus=1 --mem=4G --time=00:10:00 --pty bash
./hello
```

Jobs are balanced between users by Slurm's fairshare, so submitting fifty at
once will not get you served any sooner.

This program launches 16 blocks of 64 threads each, and the first thread of each block prints its block number. So, you will see 16 numbers as the output. 

However, if you keep re-executing the program multiple times (run "./hello"), you will see that the order of block numbers will change. This is a proof-of-concept of parallelism : Since all threads across all blocks are launched at the same time, the order in which their print message comes on the screen is not deterministic and keeps changing.

## Study Matrix Multiplication cookbook 

This is not part of the lab assignment, but only for your understanding. Before you start the programming tasks, you are encouraged to read our [matrix multiplication cookbook](https://ecatue.gitlab.io/gpu2018/pages/Cookbook/matrix_multiplication_cuda.html) and understand the introduced optimization techniques. The contents in the matrix multiplication cookbook will **possibly be treated in the final exam**. Note, you only need to read and understand the material but feel free to modify the codes and test out the techniques on different matrix sizes.



## Example - 1D Convolution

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


The values outside input range (e.g. red boxes in Figure 1) will be set to 0. So, r0 is calculated as :


<div align=center>
r0  = 0 * m0 + 0 * m1 + i0 * m2 + i1*m3 + i2* m4
</div>

The following code is the C implementation (CPU) of the 1D convolution algorithm. It consists of 2 for loops, where the outer one indicates the output index and the inner loop is the computation part. The **if** statement in the inner loop is the boundary checker. If the input index (**In_start_point**) oversteps the input range, then no multiplication will be performed because we set the values outside the range as 0.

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

The CUDA implementation of 1D Convolution is given below : 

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

The complete codes can be found in

```
./Conv/conv1d.cu
```

You can go through and run the codes using :

```
srun --partition=edu-5SIA0.gpu.q --gpus=1 --mem=4G --time=00:10:00 --pty bash
nvcc -arch=sm_75 conv1d.cu -o a.out
./a.out
```
You should see an output similar to :

```
DATA_SIZE = 4194304, MASK_WIDTH = 5, BLOCK_SIZE = 128, averaged over 100 rounds

C program time  : 86.1379 ms
Naive CUDA Kernel Execution time(without data transfer time) = 0.0706538 ms
Correctness     : PASS (max |diff| = 4.76837e-07)
GPU Speed-up = 1219.15
```

Your exact numbers will differ a little; the shape is what matters.

Two things worth noticing before you move on.

**That speed-up is kernel time only**, as the line says — it excludes copying
the data to the GPU and back. Those copies move about 34 MB and take roughly
80 times longer than the kernel itself. Including them the speed-up is nearer
4x than 330x. Keep that in mind when you reach the speed-up questions in
Task 2; it is the same effect.

**Try setting `DATA_SIZE` back to 64** (the value this example used in
previous years) and re-run. The speed-up collapses to below 1 — the GPU
becomes *slower* than the CPU. At that size the whole problem is about 5000
multiply-adds, less work than a single kernel launch costs to set up. A GPU
only pays off once there is enough work to hide that overhead.


# Programming Assignment : Image processing kernels

This is your lab assignment task.

`img-proc/` contains an image-processing pipeline that runs entirely on the
CPU. You will move two of its five stages onto the GPU.

Your kernels must produce output **byte-identical** to the CPU version and
report no errors under `compute-sanitizer`. A kernel that reads or writes
outside its arrays often gives the right answer on one run and a wrong one on
the next, so passing once is not proof of correctness.

<div align=center>
<img src="./docs/ECA2021-Conv2D.png" width="500">
</div>

<div align=center>
Fig 2: 2D convolution.
</div>

## The pipeline

| stage | operation | runs on | buffer |
|---|---|---|---|
| 1 | read the BMP | CPU (already complete) | `h_frame1` → `d_frame1` |
| 2 | greyscale (24-bit input only) | **GPU — you write this** | `d_frame2` |
| 3 | convolution (blur) | **GPU — you write this** | `d_frame3` → `h_frame3` |
| 4 | sobel edge detection | CPU (already complete) | `frame4` |
| 5 | overlay edges on the image | CPU (already complete) | `frame5` |

Stages 4 and 5 stay on the CPU, so there is no `d_frame4` or `d_frame5`;
stage 3 is where the data comes back.

The two bit depths take different routes:

```
24-bit:  1 --greyscale--> 2 --convolution 3x3--> 3
 8-bit:  1 -----------convolution 5x5-----------> 3     (no stage 2)
```

An 8-bit image is already greyscale. Your code must handle both routes; the
supplied test images cover each.

## The files

You modify **three files**. Everything else is given, already works, and
should not be changed.

| file | | what you do |
|---|---|---|
| `image_processing_functions_gpu.cu` | **you write** | implement the two kernels, `greyscale_gpu` and `convolution_gpu` |
| `main.cu` | **you complete** | the GPU driver: add the three kernel launches and the GPU timing (four `TODO`s) |
| `main.cpp` | **you add to** | the CPU driver: add timing around each stage, for the speed-up table |
| `image_processing_functions.cpp` | given | the CPU reference. **This defines correctness.** Do not modify. |
| `compare_bmp.py` | given | compares your GPU output against the CPU output. Ready to use. |
| `Makefile`, `run_*.run` | given | build targets and batch job scripts. Ready to use. |

`main.cu` compiles and runs as given, and produces an all-black image because
the kernels are never launched. That is the starting point, not a bug.

## What you write

### In `image_processing_functions_gpu.cu` — the two kernels

**`greyscale_gpu`** averages each pixel's colour channels into one 8-bit grey
value. It is *pointwise*: each output pixel depends only on the input pixel
at the same position. Input and output have different strides:

```
input  byte b of pixel (x,y):   frame_in[(y * xsize_in + x) * bytes + b]
output pixel (x,y):             frame_out[y * xsize_in + x]
```

**`convolution_gpu`** replaces each pixel with a weighted sum of its
`fxsize × fysize` neighbourhood. Three details decide whether your output
matches the CPU bit for bit:

- **The border rule.** When the filter hangs off the edge of the image, this
  lab does **not** zero-pad and does **not** clamp — it substitutes the
  **centre pixel**. Read the `else` branch of `convolution()` in the CPU
  reference and match it.
- **Accumulate in a `double`.** The weights are doubles and can be negative.
- **Clip to `[0, 255]`** before storing into a `uint8_t`.

### In `main.cu` — the launches and the GPU timing

**The three launches** (`TODO 1`–`3`): one thread per output pixel on a 2D
grid. Use ceiling division so the last column and row are covered — which
means some threads land outside the image, hence the bounds check.

**The GPU timing** (`TODO 4`): time each kernel with CUDA events — see
*Measuring speed-up* below.

### In `main.cpp` — the CPU timing

`main.cpp` runs the whole pipeline on the CPU and currently prints no
timings. Add a host timer (for example `std::chrono`) around each of the
four stages — `greyscale`, `convolution`, `sobel` and `overlay` — so you can
fill in the CPU column of the speed-up table. A host timer is correct here
because CPU code runs synchronously. Do not change anything else in it.

## Build, run and verify

**Build on the login node** — `nvcc` needs no GPU, and a compile error then
costs you nothing:

```
cd img-proc
source ../source_modules.sh
make cpu     # CPU reference
make cuda    # your GPU version
```

**Run.** The CPU reference needs no GPU. Your GPU version goes to the course
queue as a batch job:

```
sbatch run_cpu_one.run          # CPU reference  -> out-<image>.bmp
sbatch run_gpu_one.run          # your version   -> out-gpu-<image>.bmp
squeue -u $USER                 # watch them
cat logs/slurm-<jobid>.out      # output, and error (if any) is logged here
```

**Compare.** `compare_bmp.py` takes the **two output files**, not the input
image:

```
cd test-images
python3 ../compare_bmp.py out-hs-2015-02-a-hires_jpg.bmp \
                          out-gpu-hs-2015-02-a-hires_jpg.bmp
```

**Check for out-of-bounds accesses.** This needs a GPU, so batch it:

```
sbatch --partition=edu-5SIA0.gpu.q --gpus=1 --mem=4G --time=00:05:00 \
  --output=logs/slurm-%j.out \
  --wrap="source ../source_modules.sh && cd test-images && \
          compute-sanitizer ../gpu.app skylab_nasa_big.bmp"
```

A note on paths: both binaries build their output filename by prefixing the
argument, so run them from **inside** `test-images` with a bare filename.
Running `./gpu.app test-images/foo.bmp` from `img-proc/` tries to write
`out-gpu-test-images/foo.bmp` and fails. The supplied scripts already handle
this.

Test and debug on `skylab_nasa_big.bmp` (smallest, fastest). Take your final
measurements on `hs-2015-02-a-hires_jpg.bmp` (6000×1918), and check the
8-bit route with `Rocky-Mountains-Computer-Wallpaper-grey.bmp`.

`compare_bmp.py` reports *how* the images differ, and the shape usually
identifies the bug: a uniform colour means the kernel never ran, a wrong
right-hand strip means a missing bounds check, wrong borders mean the border
rule.

> If a small number of pixels differ by a little, try rebuilding with
> `nvcc -fmad=false`. By default `nvcc` fuses a multiply and an add into a
> single instruction that rounds once instead of twice — more accurate than
> the CPU, not less. Explaining such a discrepancy is worth more in your
> report than hiding it.

## Measuring speed-up

Use **CUDA events** for kernel time in `main.cu`, not the host clock: a launch is
asynchronous, so a host timer measures how long it took to *ask* the GPU to
do the work. `Conv/conv1d.cu` has a worked example. Two things that give
wrong numbers: bracketing a `cudaMemcpy` together with the kernel, and timing
the first launch, which pays for CUDA context creation. Warm up once untimed,
then time the second launch.

For the CPU column, use the host timers you added to `main.cpp`. Use the
Linux `time` command for whole-program time.

| | CPU | GPU | speed-up |
|---|---|---|---|
| greyscale | | | |
| convolution | | | |
| sobel | | *(stays on CPU)* | — |
| overlay | | *(stays on CPU)* | — |
| host↔device transfers | — | | — |
| **whole program** | | | |

### Questions for your report

1. What speed-up did each of your two kernels achieve?
2. What speed-up did the **whole program** achieve?
3. These two numbers are very different. Account for the gap using your own
   measurements — where does the GPU version actually spend its time?
4. If both your kernels became infinitely fast, what is the maximum speed-up
   the whole program could reach? Derive it from your measured numbers. What law is this? (you may have learnt it in theory lectures)
5. Compare the host↔device transfer time with the time spent computing on the
   device. What does that ratio tell you about when offloading to a GPU is
   worth it at all?

---

# Submission

Submit your **code** (as a `zip` or `tar`) and your **report** (as a PDF)
**separately** — do not put the PDF inside the archive.

## What goes in the archive

Exactly **three** source files — the only ones you modify:

| file | what you changed in it |
|---|---|
| `image_processing_functions_gpu.cu` | the two GPU kernels |
| `main.cu` | the three kernel launches, and the GPU timing |
| `main.cpp` | the CPU timing you added for the speed-up table |

Nothing else. Do not include the test images, build products (`*.app`,
`*.o`), output images (`out-*.bmp`), or Slurm logs.

## What goes in the report

Your report must include:

1. Your name and student number.
2. The names and student numbers of anyone you discussed the work with.
   Every student writes their own report individually.
3. **How you verified correctness** — state whether `compare_bmp.py` passes
   and whether `compute-sanitizer` is clean.
4. **Your answers to the questions above**, including the speed-up table.
5. A short **defect log**: the main bugs you faced, the symptom you saw, how you
   worked out the cause, and the fix.

Keep the report **short**. Do not paste large blocks of code into it.

## Final remark

The report accounts for 1 point of the overall score (max 10). Treat the
assignment as **learning material** and do it **independently**. **The lab
contents will be treated in the final exam**, where you will be asked to
explain this material without a machine in front of you.
