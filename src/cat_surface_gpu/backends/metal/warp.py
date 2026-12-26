"Device-resident FP32 spherical DARTEL using displacement interpolation."

from functools import lru_cache
import numpy as np
from cat_surface_gpu._kernels import load_kernel
from .surf2sphere import _mlx
from .dartel import _fixed_solver, _apply


@lru_cache(maxsize=1)
def _kernels():
    mx = _mlx()
    header = load_kernel(__package__, "warp_header.metal")
    definitions = {
        "small": (
            ["velocity", "scale"],
            ["displacement", "jacobian"],
            "warp_small.metal",
        ),
        "compose": (
            ["displacement", "jacobian"],
            ["out_displacement", "out_jacobian"],
            "warp_compose.metal",
        ),
        "objective": (
            ["source", "target", "displacement", "jacobian", "small_jacobian"],
            ["gradient", "hessian", "errors"],
            "warp_objective.metal",
        ),
        "transport": (
            ["gradient", "hessian", "displacement", "jacobian"],
            ["out_gradient", "out_hessian", "out_displacement", "out_jacobian"],
            "warp_transport.metal",
        ),
    }
    return {
        name: mx.fast.metal_kernel(
            name="cat_warp_" + name,
            input_names=inputs,
            output_names=outputs,
            source=load_kernel(__package__, filename),
            header=header,
            compile_options={"math_mode": "safe"},
        )
        for name, (inputs, outputs, filename) in definitions.items()
    }


def _call(name, inputs, shapes):
    mx = _mlx()
    h, w = shapes[0][-2:]
    return _kernels()[name](
        inputs=inputs,
        output_shapes=shapes,
        output_dtypes=[mx.float32] * len(shapes),
        grid=(h * w, 1, 1),
        threadgroup=(128, 1, 1),
        stream=mx.gpu,
    )


def small(velocity, scale):
    mx = _mlx()
    h, w = velocity.shape[1:]
    return _call(
        "small", [velocity, mx.array([scale], mx.float32)], [(2, h, w), (2, 2, h, w)]
    )


def compose(displacement, jacobian):
    return _call(
        "compose", [displacement, jacobian], [displacement.shape, jacobian.shape]
    )


def exponentiate(velocity, squarings):
    displacement, jacobian = small(velocity, 2.0**-squarings)
    for _ in range(squarings):
        displacement, jacobian = compose(displacement, jacobian)
    return displacement, jacobian


def objective(source, target, displacement, jacobian, small_jacobian):
    h, w = source.shape
    return _call(
        "objective",
        [source, target, displacement, jacobian, small_jacobian],
        [(2, h, w), (3, h, w), (h, w)],
    )


def transport(gradient, hessian, displacement, jacobian, squarings):
    for _ in range(squarings):
        gradient, hessian, displacement, jacobian = _call(
            "transport",
            [gradient, hessian, displacement, jacobian],
            [gradient.shape, hessian.shape, displacement.shape, jacobian.shape],
        )
    return gradient, hessian, displacement, jacobian


@lru_cache(maxsize=12)
def _step(squarings, iterations):
    mx = _mlx()
    solve = _fixed_solver(iterations)

    @mx.compile
    def run(velocity, source, target, parameters):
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
        # With zero Hessian, the existing apply kernel retains only the membrane-energy stencil.
        regularization = _apply(
            velocity,
            mx.zeros_like(hessian),
            mx.stack((parameters[0], mx.array(0, mx.float32))),
        )
        rhs = (gradient - reverse_gradient) * scale + regularization
        update = solve((hessian + reverse_hessian) * scale, rhs, parameters)
        return velocity - update, mx.sum(error) + mx.sum(reverse_error)

    return run


def run_schedule(source, target, schedule, iterations=40):
    "Upload feature grids once and keep all DARTEL state on GPU."
    mx = _mlx()
    source = np.ascontiguousarray(source, np.float32)
    target = np.ascontiguousarray(target, np.float32)
    if source.ndim != 2 or source.shape != target.shape or min(source.shape) < 1:
        raise ValueError("CAT feature sheets must have matching nonempty 2D shapes")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("CAT feature sheets must be finite")
    with mx.stream(mx.gpu):
        first, second = mx.array(source), mx.array(target)
        velocity = mx.zeros((2, *source.shape), mx.float32)
        objectives = []
        for item in schedule:
            runner = _step(int(item["time_step"]), iterations)
            parameters = mx.array([item["mu"], item["lmreg"]], mx.float32)
            for _ in range(int(item["iterations"])):
                velocity, value = runner(velocity, first, second, parameters)
                objectives.append(value)
            # Bound the lazy graph to one schedule item without pulling scalars to host.
            mx.eval(velocity, objectives)
        mx.eval(velocity)
        result = np.array(velocity).astype(np.float64)
        values = np.array(mx.stack(objectives)).astype(np.float64)
    if not np.isfinite(result).all() or not np.isfinite(values).all():
        raise FloatingPointError(
            "CAT resident Metal DARTEL produced non-finite outputs"
        )
    return result, values
