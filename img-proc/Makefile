cuda gpu.app: *.cu *.cpp
	nvcc -fmad=false -O2 -arch=sm_75 -o gpu.app main.cu image_processing_functions_gpu.cu image_processing_functions.cpp 

cpu cpu.app: *.cpp
	g++ -O2 -o cpu.app main.cpp image_processing_functions.cpp 

gpu-all cuda-all:
	rm -f test-images/out-*.bmp
	sbatch run_gpu_all.run

cpu-all:
	rm -f test-images/out-*.bmp
	sbatch run_cpu_all.run

clean:
	rm -f logs/slurm-* *.app
	rm -f test-images/out-*.bmp
