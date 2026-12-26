__device__ int wrap_x(int value, int width) {
    int result = value % width;
    return (result < 0) ? result + width : result;
}

__device__ int reflect_y(int value, int height) {
    if (height <= 1) return 0;
    int period = 2 * height;
    int result = value % period;
    if (result < 0) result += period;
    return (result >= height) ? period - result - 1 : result;
}

__device__ double sample_field(
    const double* field, double x, double y,
    int height, int width, int period) {
    int floor_x = (int)floor(x);
    int floor_y = (int)floor(y);
    double fraction_x = x - (double)floor_x;
    double fraction_y = y - (double)floor_y;
    double inverse_x = 1.0 - fraction_x;
    double inverse_y = 1.0 - fraction_y;
    int x0 = wrap_x(floor_x, width);
    int x1 = wrap_x(floor_x + 1, width);
    int y0 = reflect_y(floor_y, height);
    int y1 = reflect_y(floor_y + 1, height);
    double value00 = field[y0 * width + x0];
    double value10 = field[y0 * width + x1];
    double value01 = field[y1 * width + x0];
    double value11 = field[y1 * width + x1];
    if (period > 0) {
        double p = (double)period;
        value10 -= floor((value10 - value00) / p + 0.5) * p;
        value01 -= floor((value01 - value00) / p + 0.5) * p;
        value11 -= floor((value11 - value00) / p + 0.5) * p;
    }
    return (value00 * inverse_x + value10 * fraction_x) * inverse_y
        + (value01 * inverse_x + value11 * fraction_x) * fraction_y;
}

extern "C" __global__ void small_deformation(
    const double* velocity0, const double* velocity1,
    double* mapping0, double* mapping1,
    double* jac00, double* jac01,
    double* jac10, double* jac11,
    int height, int width, double scale) {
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
    double half_scale = 0.5 * scale;
    mapping0[index] = (double)(x + 1) + velocity0[index] * scale;
    mapping1[index] = (double)(y + 1) + velocity1[index] * scale;
    jac00[index] = 1.0
        + (velocity0[right] - velocity0[left]) * half_scale;
    jac01[index] = (velocity1[right] - velocity1[left]) * half_scale;
    jac10[index] = (velocity0[down] - velocity0[up]) * half_scale;
    jac11[index] = 1.0
        + (velocity1[down] - velocity1[up]) * half_scale;
}

extern "C" __global__ void objective_terms(
    const double* source, const double* target,
    const double* mapping0, const double* mapping1,
    const double* jac00, const double* jac01,
    const double* jac10, const double* jac11,
    double* gradient0, double* gradient1,
    double* hessian0, double* hessian1, double* hessian2,
    double* objective, int height, int width) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    int count = height * width;
    if (index >= count) return;
    double x = mapping0[index] - 1.0;
    double y = mapping1[index] - 1.0;
    int floor_x = (int)floor(x);
    int floor_y = (int)floor(y);
    double fraction_x = x - (double)floor_x;
    double fraction_y = y - (double)floor_y;
    double inverse_x = 1.0 - fraction_x;
    double inverse_y = 1.0 - fraction_y;
    int x0 = wrap_x(floor_x, width);
    int x1 = wrap_x(floor_x + 1, width);
    int y0 = reflect_y(floor_y, height);
    int y1 = reflect_y(floor_y + 1, height);
    double k22 = source[y0 * width + x0];
    double k12 = source[y0 * width + x1];
    double k21 = source[y1 * width + x0];
    double k11 = source[y1 * width + x1];
    double sampled =
        (k11 * fraction_x + k21 * inverse_x) * fraction_y
        + (k12 * fraction_x + k22 * inverse_x) * inverse_y;
    double difference = sampled - target[index];
    double derivative_x =
        (k11 - k21) * fraction_y
        + (k12 - k22) * inverse_y;
    double derivative_y =
        (k11 * fraction_x + k21 * inverse_x)
        - (k12 * fraction_x + k22 * inverse_x);
    double gradient_x =
        jac00[index] * derivative_x + jac01[index] * derivative_y;
    double gradient_y =
        jac10[index] * derivative_x + jac11[index] * derivative_y;
    gradient0[index] = gradient_x * difference;
    gradient1[index] = gradient_y * difference;
    hessian0[index] = gradient_x * gradient_x;
    hessian1[index] = gradient_y * gradient_y;
    hessian2[index] = gradient_x * gradient_y;
    objective[index] = 0.5 * difference * difference;
}

extern "C" __global__ void compose_with_jacobian(
    const double* mapping_a0, const double* mapping_a1,
    const double* jacobian_a,
    const double* mapping_b0, const double* mapping_b1,
    const double* jacobian_b,
    double* mapping_out0, double* mapping_out1,
    double* jacobian_out,
    int height, int width) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    int count = height * width;
    if (index >= count) return;
    double query_x = mapping_a0[index] - 1.0;
    double query_y = mapping_a1[index] - 1.0;
    double mapping_value0 = sample_field(
        mapping_b0, query_x, query_y, height, width, width);
    double mapping_value1 = sample_field(
        mapping_b1, query_x, query_y, height, width, height);
    mapping_out0[index] = mapping_value0;
    mapping_out1[index] = mapping_value1;

    double sampled00 = sample_field(
        jacobian_b + 0 * count, query_x, query_y,
        height, width, 0);
    double sampled01 = sample_field(
        jacobian_b + 1 * count, query_x, query_y,
        height, width, 0);
    double sampled10 = sample_field(
        jacobian_b + 2 * count, query_x, query_y,
        height, width, 0);
    double sampled11 = sample_field(
        jacobian_b + 3 * count, query_x, query_y,
        height, width, 0);
    double a00 = jacobian_a[0 * count + index];
    double a01 = jacobian_a[1 * count + index];
    double a10 = jacobian_a[2 * count + index];
    double a11 = jacobian_a[3 * count + index];
    jacobian_out[0 * count + index] = a00 * sampled00 + a01 * sampled10;
    jacobian_out[1 * count + index] = a00 * sampled01 + a01 * sampled11;
    jacobian_out[2 * count + index] = a10 * sampled00 + a11 * sampled10;
    jacobian_out[3 * count + index] = a10 * sampled01 + a11 * sampled11;
}

extern "C" __global__ void apply_membrane_hessian(
    const double* field0, const double* field1,
    const double* hessian0, const double* hessian1,
    const double* hessian2, double* output0, double* output1,
    int height, int width, double mu, double identity_weight) {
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
    double center = 4.0 * mu + identity_weight;
    double membrane0 = center * field0[index]
        - mu * (field0[left] + field0[right]
                + field0[up] + field0[down]);
    double membrane1 = center * field1[index]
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
    const double* residual0, const double* residual1,
    const double* hessian0, const double* hessian1,
    const double* hessian2, double* output0, double* output1,
    int count, double diagonal) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    double diagonal0 = hessian0[index] + diagonal;
    double diagonal1 = hessian1[index] + diagonal;
    double cross = hessian2[index];
    double determinant = diagonal0 * diagonal1 - cross * cross;
    if (determinant < 1.0e-30) determinant = 1.0e-30;
    output0[index] = (diagonal1 * residual0[index]
                      - cross * residual1[index]) / determinant;
    output1[index] = (diagonal0 * residual1[index]
                      - cross * residual0[index]) / determinant;
}

extern "C" __global__ void update_solution_residual(
    double* solution0, double* solution1,
    double* residual0, double* residual1,
    const double* direction0, const double* direction1,
    const double* applied0, const double* applied1,
    const double* step, int count) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    double value = *step;
    solution0[index] += value * direction0[index];
    solution1[index] += value * direction1[index];
    residual0[index] -= value * applied0[index];
    residual1[index] -= value * applied1[index];
}

extern "C" __global__ void update_direction(
    double* direction0, double* direction1,
    const double* preconditioned0,
    const double* preconditioned1,
    const double* beta, int count) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index >= count) return;
    double value = *beta;
    direction0[index] = preconditioned0[index]
        + value * direction0[index];
    direction1[index] = preconditioned1[index]
        + value * direction1[index];
}

extern "C" __global__ void relax_membrane(
    double* field, const double* hessian, const double* rhs,
    int height, int width, int parity,
    double center, double vertical, double horizontal) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    int count = height * width;
    if (index >= count) return;
    int y = index / width;
    int x = index - y * width;
    if (((x + y) & 1) != parity) return;
    int left_x = (x == 0) ? width - 1 : x - 1;
    int right_x = (x + 1 == width) ? 0 : x + 1;
    int up_y;
    int down_y;
    if (height == 1) {
        up_y = 0;
        down_y = 0;
    } else {
        up_y = (y == 0) ? 0 : y - 1;
        down_y = (y + 1 == height) ? height - 1 : y + 1;
    }
    int left = y * width + left_x;
    int right = y * width + right_x;
    int up = up_y * width + x;
    int down = down_y * width + x;
    double a00 = hessian[index];
    double a11 = hessian[count + index];
    double a01 = hessian[2 * count + index];
    double sux = rhs[index]
        - vertical * (field[up] + field[down])
        - horizontal * (field[left] + field[right]);
    double suy = rhs[count + index]
        - vertical * (field[count + up] + field[count + down])
        - horizontal * (field[count + left] + field[count + right]);
    double diagonal_x = a00 + center;
    double diagonal_y = a11 + center;
    double determinant = diagonal_x * diagonal_y - a01 * a01;
    if (determinant < 1.0e-30) determinant = 1.0e-30;
    field[index] = (diagonal_y * sux - a01 * suy) / determinant;
    field[count + index] = (diagonal_x * suy - a01 * sux) / determinant;
}
