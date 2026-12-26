extern "C" __global__ void apply_membrane_hessian(
    const float* field0, const float* field1,
    const float* hessian0, const float* hessian1,
    const float* hessian2, float* output0, float* output1,
    int height, int width, float mu, float identity_weight) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    int count = height * width;
    if (index >= count) return;
    int y = index / width;
    int x = index - y * width;
    int left_x = (x == 0) ? width - 1 : x - 1;
    int right_x = (x + 1 == width) ? 0 : x + 1;
    int up_y = (y == 0) ? 0 : y - 1;
    int down_y = (y + 1 == height) ? height - 1 : y + 1;
    int left = y * width + left_x;
    int right = y * width + right_x;
    int up = up_y * width + x;
    int down = down_y * width + x;
    float center = 4.0f * mu + identity_weight;
    float membrane0 = center * field0[index]
        - mu * (field0[left] + field0[right]
                + field0[up] + field0[down]);
    float membrane1 = center * field1[index]
        - mu * (field1[left] + field1[right]
                + field1[up] + field1[down]);
    output0[index] = membrane0
        + hessian0[index] * field0[index]
        + hessian2[index] * field1[index];
    output1[index] = membrane1
        + hessian1[index] * field1[index]
        + hessian2[index] * field0[index];
}

extern "C" __global__ void apply_preconditioner(
    const float* residual0, const float* residual1,
    const float* hessian0, const float* hessian1,
    const float* hessian2, float* output0, float* output1,
    int count, float diagonal) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    float diagonal0 = hessian0[index] + diagonal;
    float diagonal1 = hessian1[index] + diagonal;
    float cross = hessian2[index];
    float scale=fmaxf(fmaxf(fabsf(diagonal0),fabsf(diagonal1)),fmaxf(fabsf(cross),1e-20f));
    diagonal0/=scale;diagonal1/=scale;cross/=scale;
    float denominator=scale*fmaxf(diagonal0*diagonal1-cross*cross,1e-30f);
    output0[index]=(diagonal1/denominator)*residual0[index]-(cross/denominator)*residual1[index];
    output1[index]=(diagonal0/denominator)*residual1[index]-(cross/denominator)*residual0[index];
}

extern "C" __global__ void update_solution_residual(
    float* solution0, float* solution1,
    float* residual0, float* residual1,
    const float* direction0, const float* direction1,
    const float* applied0, const float* applied1,
    const float* step, int count) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    float value = *step;
    solution0[index] += value * direction0[index];
    solution1[index] += value * direction1[index];
    residual0[index] -= value * applied0[index];
    residual1[index] -= value * applied1[index];
}

extern "C" __global__ void update_direction(
    float* direction0, float* direction1,
    const float* preconditioned0,
    const float* preconditioned1,
    const float* beta, int count) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    float value = *beta;
    direction0[index] = preconditioned0[index]
        + value * direction0[index];
    direction1[index] = preconditioned1[index]
        + value * direction1[index];
}
