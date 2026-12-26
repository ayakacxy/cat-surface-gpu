"""CUDA/CuPy kernels and fused PCG solver for spherical DARTEL."""

from __future__ import annotations

from functools import lru_cache
import os

import numpy as np

from cat_surface_gpu._kernels import load_kernel


@lru_cache(maxsize=1)
def _get_dartel_module():
    """Compile the packaged FP64 spherical DARTEL CUDA module on demand."""

    import cupy as cp

    return cp.RawModule(
        code=load_kernel(__package__, "dartel.cuh"),
        options=("--std=c++11",),
        name_expressions=(
            "small_deformation",
            "objective_terms",
            "compose_with_jacobian",
            "apply_membrane_hessian",
            "apply_preconditioner",
            "update_solution_residual",
            "update_direction",
            "relax_membrane",
        ),
    )


def _get_small_deformation_kernel():
    """Lazily build the fused FP64 smalldef and Jacobian kernel."""

    return _get_dartel_module().get_function("small_deformation")


def _get_objective_kernel():
    """Lazily build the fused FP64 unweighted objective, gradient, and Hessian kernel."""

    return _get_dartel_module().get_function("objective_terms")


def _get_compose_jacobian_kernel():
    """Lazily build the fused FP64 map and Jacobian composition kernel."""

    return _get_dartel_module().get_function("compose_with_jacobian")


def _get_pcg_kernels():
    """Lazily build FP64 membrane operator and pointwise update kernels for PCG."""

    module = _get_dartel_module()
    return tuple(
        module.get_function(name)
        for name in (
            "apply_membrane_hessian",
            "apply_preconditioner",
            "update_solution_residual",
            "update_direction",
        )
    )


def _get_fmg_relax_kernel():
    """Lazily build the CuPy FMG red-black checkerboard relaxation kernel."""

    return _get_dartel_module().get_function("relax_membrane")


def _solve_membrane_system_cupy_fused(
    hessian,
    right_hand_side,
    *,
    mu: float,
    identity_weight: float,
    max_iterations: int,
    relative_tolerance: float,
    check_interval: int | None = None,
):
    """Run CuPy PCG using fused CUDA kernels while preserving per-iteration convergence checks."""

    import cupy as cp

    configured_interval = (
        int(os.environ.get("CAT_SURFACE_PCG_CHECK_INTERVAL", "1"))
        if check_interval is None
        else int(check_interval)
    )
    if (
        configured_interval == 0
        and max_iterations > 0
        and os.environ.get("CAT_SURFACE_PCG_GRAPH", "1") == "1"
        and hessian.dtype == cp.float64
        and right_hand_side.dtype == cp.float64
        and hessian.flags.c_contiguous
        and right_hand_side.flags.c_contiguous
        and right_hand_side.ndim == 3
        and right_hand_side.shape[0] == 2
        and hessian.shape == (3, *right_hand_side.shape[1:])
    ):
        from cat_surface_gpu.backends.cuda.pcg_graph import solve_fixed_pcg

        return solve_fixed_pcg(
            hessian, right_hand_side, mu, identity_weight, max_iterations
        )

    apply_kernel, precondition_kernel, update_kernel, direction_kernel = (
        _get_pcg_kernels()
    )
    height, width = map(int, right_hand_side.shape[1:])
    count = height * width
    blocks = (count + 255) // 256
    hessian0, hessian1, hessian2 = hessian
    solution = cp.zeros_like(right_hand_side)
    residual = right_hand_side.copy()
    preconditioned = cp.empty_like(right_hand_side)
    direction = cp.empty_like(right_hand_side)
    applied = cp.empty_like(right_hand_side)
    diagonal = 4.0 * float(mu) + float(identity_weight)
    precondition_arguments = (
        residual[0],
        residual[1],
        hessian0,
        hessian1,
        hessian2,
        preconditioned[0],
        preconditioned[1],
        np.int32(count),
        np.float64(diagonal),
    )
    precondition_kernel((blocks,), (256,), precondition_arguments)
    direction[...] = preconditioned
    residual_dot = cp.sum(residual * preconditioned, dtype=cp.float64)
    initial_norm = cp.sqrt(cp.sum(right_hand_side * right_hand_side, dtype=cp.float64))
    threshold = float(relative_tolerance) * cp.maximum(initial_norm, 1.0e-30)
    # When interval is 0, run the full fixed iteration budget without mid-run convergence checks;
    # iteration count is unchanged, avoiding a per-iteration residual scalar sync to CPU.
    check_interval = max(0, configured_interval)
    for completed in range(1, int(max_iterations) + 1):
        apply_kernel(
            (blocks,),
            (256,),
            (
                direction[0],
                direction[1],
                hessian0,
                hessian1,
                hessian2,
                applied[0],
                applied[1],
                np.int32(height),
                np.int32(width),
                np.float64(mu),
                np.float64(identity_weight),
            ),
        )
        denominator = cp.sum(direction * applied, dtype=cp.float64)
        step = residual_dot / cp.maximum(denominator, 1.0e-30)
        update_kernel(
            (blocks,),
            (256,),
            (
                solution[0],
                solution[1],
                residual[0],
                residual[1],
                direction[0],
                direction[1],
                applied[0],
                applied[1],
                step,
                np.int32(count),
            ),
        )
        if check_interval > 0 and (
            completed % check_interval == 0 or completed == int(max_iterations)
        ):
            if bool(
                (
                    cp.sqrt(cp.sum(residual * residual, dtype=cp.float64)) <= threshold
                ).item()
            ):
                return solution, completed
        if completed == int(max_iterations):
            # Skip preconditioner and dot product on the final iteration since no next direction is needed.
            break
        precondition_kernel(
            (blocks,),
            (256,),
            (
                residual[0],
                residual[1],
                hessian0,
                hessian1,
                hessian2,
                preconditioned[0],
                preconditioned[1],
                np.int32(count),
                np.float64(diagonal),
            ),
        )
        next_dot = cp.sum(residual * preconditioned, dtype=cp.float64)
        beta = next_dot / cp.where(residual_dot == 0.0, 1.0, residual_dot)
        direction_kernel(
            (blocks,),
            (256,),
            (
                direction[0],
                direction[1],
                preconditioned[0],
                preconditioned[1],
                beta,
                np.int32(count),
            ),
        )
        residual_dot = next_dot
    return solution, int(max_iterations)


__all__ = [
    "_get_compose_jacobian_kernel",
    "_get_dartel_module",
    "_get_fmg_relax_kernel",
    "_get_objective_kernel",
    "_get_pcg_kernels",
    "_get_small_deformation_kernel",
    "_solve_membrane_system_cupy_fused",
]
