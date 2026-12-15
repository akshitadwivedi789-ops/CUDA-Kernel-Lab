# CUDA Kernel Lab

A collection of CUDA C++ kernel implementations exploring GPU parallel
computing, memory management, thread synchronisation and parallel
algorithms from scratch.

## Overview

This project documents my exploration of GPU programming using CUDA.
The implementations progress from fundamental vector operations to
matrix multiplication, parallel reduction, convolution and GPU memory
access patterns.

The repository contains 17 standalone CUDA experiments organised
by computational concept.

## Features

- Vector addition and multiplication
- Multi-block parallel execution
- Two-dimensional thread indexing
- Matrix addition and transposition
- Element-wise matrix multiplication
- Standard matrix multiplication
- Tiled matrix multiplication using shared memory
- Global and shared memory reduction
- Warp-sized tree reduction
- Single-threaded 2D convolution
- Parallel 2D convolution
- Shared memory convolution
- Contiguous and strided memory access
- GPU output correctness verification

## Tech Stack

- CUDA C++
- NVIDIA CUDA Runtime API
- NVIDIA T4 GPU
- Google Colab
- NVIDIA CUDA Compiler (NVCC)

## Repository Structure

```text
CUDA-Kernel-Lab/
├── fundamentals/
│   ├── vector_add.cu
│   ├── vector_multiply.cu
│   └── multiblock_add.cu
├── matrix/
│   ├── matrix_add.cu
│   ├── matrix_transpose.cu
│   ├── multiblock_transpose.cu
│   ├── elementwise_multiply.cu
│   ├── matrix_multiply.cu
│   └── tiled_matmul.cu
├── reduction/
│   ├── global_reduction.cu
│   ├── shared_reduction.cu
│   └── warp_reduction.cu
├── convolution/
│   ├── single_thread.cu
│   ├── parallel.cu
│   └── shared_memory.cu
├── memory/
│   ├── contiguous_access.cu
│   └── strided_access.cu
├── .gitignore
├── test_results.txt
└── README.md
```

## Kernel Categories

### Fundamentals

Explores thread indexing, vector operations, GPU memory allocation
and multi-block kernel execution.

### Matrix Operations

Explores two-dimensional indexing, matrix transposition, matrix
multiplication and shared memory tiling.

### Parallel Reduction

Implements tree-based reduction using global memory, shared memory
and warp-sized thread blocks.

### Convolution

Explores three approaches to 2D convolution:

- Single-threaded computation
- Parallel computation
- Cooperative shared memory loading

### Memory Access

Explores contiguous and strided global memory access patterns
using over one million output elements, with correctness verification.

## Build and Run

Requirements:

- CUDA-compatible NVIDIA GPU
- NVIDIA CUDA Toolkit
- NVCC compiler

Each CUDA file is a standalone program and should be compiled
individually.

Example:

```bash
nvcc fundamentals/vector_add.cu -o vector_add
./vector_add
```
## Testing and Verification

All 17 CUDA programs were individually compiled and executed
using an NVIDIA T4 GPU through Google Colab.

All observed outputs matched the expected results.

Verified outputs are documented in `test_results.txt`.

## Project Objectives

- Understand GPU execution architecture.
- Implement parallel algorithms from scratch.
- Explore global and shared memory behaviour.
- Understand thread synchronisation and race conditions.
- Explore memory coalescing and data reuse.
- Establish a foundation for GPU-accelerated machine learning.

## Development Status

This repository is an experimental CUDA programming project.

The implementations prioritise understanding GPU programming
concepts rather than production-level optimisation.

Some kernels use fixed input dimensions and execution configurations.
Formal performance benchmarking, comprehensive CUDA error handling
and automated testing are planned areas for further development.
