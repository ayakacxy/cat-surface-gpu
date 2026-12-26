"FP32 Metal PCG for the regularized two-component CAT membrane-energy system."

from functools import lru_cache

import numpy as np

from cat_surface_gpu._kernels import compose_kernel_sources, load_kernel
from .surf2sphere import _mlx


@lru_cache(maxsize=1)
def _apply_kernel():
    mx = _mlx()
    return mx.fast.metal_kernel(
        name="cat_membrane_apply_fp32",
        input_names=["field", "hessian", "parameters"],
        output_names=["output"],
        source=load_kernel(__package__, "dartel_apply.metal"),
        compile_options={"math_mode": "safe"},
    )


def _apply(field, hessian, parameters):
    mx = _mlx()
    return _apply_kernel()(
        inputs=[field, hessian, parameters],
        output_shapes=[field.shape],
        output_dtypes=[mx.float32],
        grid=(field.shape[1] * field.shape[2], 1, 1),
        threadgroup=(128, 1, 1),
        stream=mx.gpu,
    )[0]


def _inverse_blocks(hessian, parameters):
    mx = _mlx()
    diagonal = 4 * parameters[0] + parameters[1]
    a, b, c = hessian[0] + diagonal, hessian[1] + diagonal, hessian[2]
    scale = mx.maximum(mx.maximum(mx.abs(a), mx.abs(b)), mx.maximum(mx.abs(c), 1e-20))
    a, b, c = a / scale, b / scale, c / scale
    denominator = scale * mx.maximum(a * b - c * c, 1e-30)
    return b / denominator, a / denominator, -c / denominator


def _precondition(residual, inverse):
    mx = _mlx()
    a, b, c = inverse
    return mx.stack(
        (a * residual[0] + c * residual[1], b * residual[1] + c * residual[0])
    )


@lru_cache(maxsize=1)
def _fused_kernels():
    mx = _mlx()
    apply = mx.fast.metal_kernel(
        name="cat_pcg_apply_reduce",
        input_names=["field", "hessian", "parameters"],
        output_names=["output", "partial"],
        source=compose_kernel_sources(
            __package__, ("dartel_apply_reduce.metal", "dartel_reduce.metal")
        ),
        compile_options={"math_mode": "safe"},
    )
    update = mx.fast.metal_kernel(
        name="cat_pcg_update_reduce",
        input_names=[
            "solution",
            "residual",
            "direction",
            "applied",
            "inverse",
            "scalars",
        ],
        output_names=["out_solution", "out_residual", "out_z", "partial"],
        source=compose_kernel_sources(
            __package__, ("dartel_update_reduce.metal", "dartel_reduce.metal")
        ),
        compile_options={"math_mode": "safe"},
    )
    return apply, update


@lru_cache(maxsize=4)
def _fixed_solver(iterations):
    mx = _mlx()
    apply, update = _fused_kernels()

    @mx.compile
    def solve(hessian, rhs, parameters):
        inverse = mx.stack(_inverse_blocks(hessian, parameters))
        solution = mx.zeros_like(rhs)
        residual = rhs
        direction = _precondition(rhs, inverse)
        dot = mx.sum(rhs * direction)
        groups = (rhs.shape[1] * rhs.shape[2] + 127) // 128
        for index in range(iterations):
            # All threads participate in the partial reduction, including tail threads.
            applied, partial = apply(
                inputs=[direction, hessian, parameters],
                output_shapes=[rhs.shape, (groups,)],
                output_dtypes=[mx.float32] * 2,
                grid=(groups * 128, 1, 1),
                threadgroup=(128, 1, 1),
                stream=mx.gpu,
            )
            solution, residual, preconditioned, partial = update(
                inputs=[
                    solution,
                    residual,
                    direction,
                    applied,
                    inverse,
                    mx.stack((dot, mx.sum(partial))),
                ],
                output_shapes=[rhs.shape, rhs.shape, rhs.shape, (groups,)],
                output_dtypes=[mx.float32] * 4,
                grid=(groups * 128, 1, 1),
                threadgroup=(128, 1, 1),
                stream=mx.gpu,
            )
            if index + 1 < iterations:
                next_dot = mx.sum(partial)
                beta = mx.where(dot != 0, next_dot / mx.maximum(dot, 1e-30), 0)
                direction = preconditioned + beta * direction
                dot = next_dot
        return solution

    return solve


def solve_membrane_system_metal(
    hessian,
    right_hand_side,
    *,
    mu,
    identity_weight,
    max_iterations=40,
    relative_tolerance=1e-6,
    check_interval=0,
):
    "Run fixed PCG iterations on GPU and return one CPU FP64 update. GPU arithmetic uses FP32 while outer CAT deformation operations stay in FP64; a nonzero check interval keeps explicit residual checks."
    mx = _mlx()
    rhs = np.ascontiguousarray(right_hand_side, dtype=np.float32)
    hessian = np.ascontiguousarray(hessian, dtype=np.float32)
    if rhs.ndim != 3 or rhs.shape[0] != 2 or hessian.shape != (3, *rhs.shape[1:]):
        raise ValueError("CAT PCG requires rhs (2,H,W) and Hessian (3,H,W)")
    if not np.isfinite(rhs).all() or not np.isfinite(hessian).all():
        raise ValueError("CAT PCG inputs must be finite")
    if (
        not np.isfinite([mu, identity_weight, relative_tolerance]).all()
        or mu < 0
        or identity_weight <= 0
        or max_iterations < 1
        or relative_tolerance < 0
        or min(rhs.shape[1:]) < 1
    ):
        raise ValueError(
            "CAT Metal PCG requires nonnegative mu, positive damping and iterations"
        )
    if not np.any(rhs):
        return np.zeros(rhs.shape, np.float64), 0
    interval = 1 if check_interval is None else max(0, int(check_interval))
    with mx.stream(mx.gpu):
        h, b = mx.array(hessian), mx.array(rhs)
        parameters = mx.array([mu, identity_weight], mx.float32)
        if interval == 0:
            solution = _fixed_solver(max_iterations)(h, b, parameters)
            completed = max_iterations
        else:
            inverse = _inverse_blocks(h, parameters)
            solution, residual = mx.zeros_like(b), b
            direction = _precondition(residual, inverse)
            dot = mx.sum(residual * direction)
            threshold = relative_tolerance * mx.sqrt(mx.sum(b * b))
            for completed in range(1, max_iterations + 1):
                applied = _apply(direction, h, parameters)
                step = dot / mx.maximum(mx.sum(direction * applied), 1e-30)
                solution, residual = (
                    solution + step * direction,
                    residual - step * applied,
                )
                if completed % interval == 0 or completed == max_iterations:
                    if bool((mx.sqrt(mx.sum(residual * residual)) <= threshold).item()):
                        break
                preconditioned = _precondition(residual, inverse)
                next_dot = mx.sum(residual * preconditioned)
                direction = (
                    preconditioned
                    + mx.where(dot != 0, next_dot / mx.maximum(dot, 1e-30), 0)
                    * direction
                )
                dot = next_dot
                mx.eval(solution, residual, direction, dot)
        mx.eval(solution)
        output = np.array(solution).astype(np.float64)
    if not np.isfinite(output).all():
        raise FloatingPointError("CAT Metal PCG produced a non-finite update")
    return output, completed
