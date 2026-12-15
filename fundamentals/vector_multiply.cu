#include <iostream>
#include <cuda_runtime.h>

#define C 9

__global__ void multiply(int *a) {
    int id = threadIdx.x;

    if (id < C) {
        a[id] = a[id] * 2;
    }
}

int main() {
    int *a;

    int h_a[C] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    int ans[C] = {0};

    cudaMalloc((void**)&a, C * sizeof(int));

    cudaMemcpy(a, h_a, C * sizeof(int), cudaMemcpyHostToDevice);

    multiply<<<1, C>>>(a);

    cudaMemcpy(ans, a, C * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < C; i++) {
        std::cout << h_a[i] << " = " << ans[i] << std::endl;
    }

    cudaFree(a);

    return 0;
}
