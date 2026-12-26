"GPU-resident FP32 CUDA DARTEL using local displacement interpolation."

from functools import lru_cache
import numpy as np
from cat_surface_gpu._kernels import load_kernel
from cat_surface_gpu.backends.cuda.pcg_fp32 import solve_fixed_pcg, _get_pcg_kernels


@lru_cache(maxsize=8)
def _kernels(device):
    "Cache the four fused kernel groups per device."
    import cupy as cp

    module = cp.RawModule(
        code=load_kernel(__package__, "warp.cuh"),
        options=("--std=c++11", "--fmad=false"),
    )
    return {
        name: module.get_function(name)
        for name in ("small", "compose", "objective", "transport")
    }


def _call(name, inputs, shapes):
    "Allocate gradient, Hessian, or deformation output by spatial shape and launch kernel."
    import cupy as cp

    outputs = tuple(cp.empty(shape, cp.float32) for shape in shapes)
    h, w = shapes[0][-2:]
    _kernels(cp.cuda.Device().id)[name](
        ((h * w + 127) // 128,), (128,), (*inputs, *outputs, np.int32(h), np.int32(w))
    )
    return outputs


def small(velocity, scale):
    "Build small-deformation displacement and Jacobian."
    import cupy as cp

    h, w = velocity.shape[1:]
    return _call(
        "small", (velocity, cp.asarray([scale], cp.float32)), ((2, h, w), (2, 2, h, w))
    )


def compose(displacement, jacobian):
    "Compose local displacements and their Jacobians."
    return _call(
        "compose", (displacement, jacobian), (displacement.shape, jacobian.shape)
    )


def objective(source, target, displacement, jacobian, small_jacobian):
    "Compute gradient, Hessian, and error for the symmetric objective."
    h, w = source.shape
    return _call(
        "objective",
        (source, target, displacement, jacobian, small_jacobian),
        ((2, h, w), (3, h, w), (h, w)),
    )


def transport(gradient, hessian, displacement, jacobian, squarings):
    "Transport derivatives via scaling-and-squaring."
    for _ in range(squarings):
        gradient, hessian, displacement, jacobian = _call(
            "transport",
            (gradient, hessian, displacement, jacobian),
            (gradient.shape, hessian.shape, displacement.shape, jacobian.shape),
        )
    return gradient, hessian, displacement, jacobian


def step(velocity, source, target, squarings, iterations, mu, identity_weight):
    "Run symmetric deformation update, keeping 40 PCG iterations by default."
    import cupy as cp

    scale = 2.0**-squarings
    forward, forward_jacobian = small(velocity, scale)
    mapping, jacobian = forward, forward_jacobian
    for _ in range(squarings):
        mapping, jacobian = compose(mapping, jacobian)
    gradient, hessian, error = objective(
        source, target, mapping, jacobian, forward_jacobian
    )
    backward, backward_jacobian = small(velocity, -scale)
    gradient, hessian, mapping, jacobian = transport(
        gradient, hessian, backward, backward_jacobian, squarings
    )
    reverse_gradient, reverse_hessian, reverse_error = objective(
        target, source, mapping, jacobian, backward_jacobian
    )
    reverse_gradient, reverse_hessian, _, _ = transport(
        reverse_gradient, reverse_hessian, forward, forward_jacobian, squarings
    )
    h, w = source.shape
    regularization = cp.empty_like(velocity)
    zeros = cp.zeros_like(hessian)
    _get_pcg_kernels(cp.cuda.Device().id)[0](
        ((h * w + 255) // 256,),
        (256,),
        (
            velocity[0],
            velocity[1],
            *zeros,
            regularization[0],
            regularization[1],
            np.int32(h),
            np.int32(w),
            np.float32(mu),
            np.float32(0),
        ),
    )
    rhs = (gradient - reverse_gradient) * scale + regularization
    update, _ = solve_fixed_pcg(
        (hessian + reverse_hessian) * scale, rhs, mu, identity_weight, iterations
    )
    return velocity - update, cp.sum(error) + cp.sum(reverse_error)


def run_schedule(source, target, schedule, iterations=40):
    "Keep the scale schedule device-resident and restore the final FP64 exponential-map interface."
    import cupy as cp

    source = np.ascontiguousarray(source, np.float32)
    target = np.ascontiguousarray(target, np.float32)
    if (
        source.ndim != 2
        or source.shape != target.shape
        or min(source.shape) < 1
        or iterations < 1
    ):
        raise ValueError("Invalid CUDA DARTEL sheets or iterations")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("CUDA DARTEL sheets must be finite")
    first, second = cp.asarray(source), cp.asarray(target)
    velocity = cp.zeros((2, *source.shape), cp.float32)
    objectives = []
    for item in schedule:
        for _ in range(int(item["iterations"])):
            velocity, value = step(
                velocity,
                first,
                second,
                int(item["time_step"]),
                iterations,
                float(item["mu"]),
                float(item["lmreg"]),
            )
            objectives.append(value)
    values = cp.stack(objectives) if objectives else cp.empty(0, cp.float32)
    if not bool(cp.isfinite(velocity).all().item()) or not bool(
        cp.isfinite(values).all().item()
    ):
        raise FloatingPointError("CAT resident CUDA DARTEL produced non-finite outputs")
    return velocity.astype(cp.float64), values.astype(cp.float64)
