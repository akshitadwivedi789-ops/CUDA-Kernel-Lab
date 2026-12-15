#include <iostream>
#include <cuda_runtime.h>

#define WIDTH 3
#define GRID 9

__global__ void add(int *a, int *b, int *c) {
    int Idx = threadIdx.x;
    int Idy = threadIdx.y;

    int Id = Idy * WIDTH + Idx;

    c[Id] = a[Id] + b[Id];
}

int main() {
    int h_a[GRID] = {1,2,3,4,5,6,7,8,9};
    int h_b[GRID] = {9,8,7,6,5,4,3,2,1};
    int h_c[GRID] = {0};

    int *a, *b, *c;

    cudaMalloc((void**)&a, GRID * sizeof(int));
    cudaMalloc((void**)&b, GRID * sizeof(int));
    cudaMalloc((void**)&c, GRID * sizeof(int));

    cudaMemcpy(a, h_a, GRID * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(b, h_b, GRID * sizeof(int), cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(WIDTH, WIDTH);

    add<<<1, threadsPerBlock>>>(a, b, c);

    cudaMemcpy(h_c, c, GRID * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < WIDTH; i++) {
        for (int c = 0; c < WIDTH; c++) {
            std::cout << h_c[i * WIDTH + c] << " ";
        }
        std::cout << std::endl;
    }

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);

    return 0;
}
