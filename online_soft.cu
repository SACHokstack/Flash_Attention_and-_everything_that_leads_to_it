#include <stdio.h>
#include <cuda_runtime.h>

__global__ void online_softmax(float *input,float *output,int M,int N){

    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row >= M) return;

    float x_max = -INFINITY;
    float norm =0.0f;

    for( int col=0;col <N;col++){
        int i =row * N +col;

        float curr  = input[i];

        if (curr > x_max){

            norm = norm * expf(x_max -curr);
            x_max =curr;
        }

        norm += expf(curr -x_max);
    }

    for ( int col=0;col <N;col++){
        int i = row * N + col;

        output[i] = expf(input[i] -x_max)/norm;
    }
}