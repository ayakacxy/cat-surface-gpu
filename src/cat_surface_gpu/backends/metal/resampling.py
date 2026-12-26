"Bounded-grid nearest-vertex search and barycentric interpolation stencil on Metal."

from functools import lru_cache
import numpy as np
from numba import njit
from cat_surface_gpu._kernels import load_kernel
from .surf2sphere import _mlx


@njit(cache=True)
def _pack(cells):
    counts = np.zeros(64**3 + 1, np.int32)
    for cell in cells:
        counts[cell + 1] += 1
    for i in range(1, len(counts)):
        counts[i] += counts[i - 1]
    cursor = counts[:-1].copy()
    ordered = np.empty(len(cells), np.int32)
    for i in range(len(cells)):
        cell = cells[i]
        ordered[cursor[cell]] = i
        cursor[cell] += 1
    return counts, ordered


@lru_cache(maxsize=1)
def _kernels():
    mx = _mlx()
    return (
        mx.fast.metal_kernel(
            name="cat_grid_nearest_fp32",
            input_names=["source", "target", "offsets", "ordered", "parameters"],
            output_names=["nearest"],
            source=load_kernel(__package__, "resampling_nearest.metal"),
            compile_options={"math_mode": "safe"},
        ),
        mx.fast.metal_kernel(
            name="cat_barycentric_fp32",
            input_names=["source", "faces", "target", "nearest", "incident", "degree"],
            output_names=["selected", "barycentric"],
            header=load_kernel(__package__, "resampling_closest_header.metal"),
            source=load_kernel(__package__, "resampling_stencil.metal"),
            compile_options={"math_mode": "safe"},
        ),
    )


def build_stencil(source, faces, target, topology=None):
    from ...resampling import ResamplingStencil, build_resampling_topology

    mx = _mlx()
    source = np.ascontiguousarray(source, np.float32)
    target = np.ascontiguousarray(target, np.float32)
    faces = np.ascontiguousarray(faces, np.int32)
    if (
        source.ndim != 2
        or source.shape[1] != 3
        or len(source) < 4
        or target.ndim != 2
        or target.shape[1] != 3
    ):
        raise ValueError("Metal resampling requires source (N>=4,3) and target (M,3)")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or (faces.size and (faces.min() < 0 or faces.max() >= len(source)))
    ):
        raise ValueError("Metal resampling requires valid triangle indices")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Metal resampling coordinates must be finite")
    if not len(target):
        return ResamplingStencil(np.empty(0, np.int32), np.empty((0, 3), np.float64))
    origin = source.min(axis=0)
    span = float(np.max(source.max(axis=0) - origin))
    cell = np.float32(max(span, 1e-6) / 64)
    bins = np.clip(np.floor((source - origin) / cell), 0, 63).astype(np.int32)
    cells = bins[:, 0] + 64 * (bins[:, 1] + 64 * bins[:, 2])
    offsets, ordered = _pack(cells)
    tables = (
        topology
        if topology is not None
        else build_resampling_topology(faces, len(source), binary_cache=True)
    )
    with mx.stream(mx.gpu):
        source_gpu, target_gpu = mx.array(source), mx.array(target)
        nearest_kernel, stencil_kernel = _kernels()
        nearest = nearest_kernel(
            inputs=[
                source_gpu,
                target_gpu,
                mx.array(offsets),
                mx.array(ordered),
                mx.array(np.r_[origin, cell].astype(np.float32)),
            ],
            output_shapes=[(len(target), 4)],
            output_dtypes=[mx.int32],
            grid=(len(target), 1, 1),
            threadgroup=(128, 1, 1),
            stream=mx.gpu,
        )[0]
        indices, weights = stencil_kernel(
            inputs=[
                source_gpu,
                mx.array(faces),
                target_gpu,
                nearest,
                mx.array(tables.incident_faces),
                mx.array(tables.incident_counts),
            ],
            output_shapes=[(len(target),), (len(target), 3)],
            output_dtypes=[mx.int32, mx.float32],
            grid=(len(target), 1, 1),
            threadgroup=(128, 1, 1),
            stream=mx.gpu,
        )
        mx.eval(indices, weights)
        indices = np.array(indices)
        weights = np.array(weights).astype(np.float64)
    if np.any(indices < 0) or not np.isfinite(weights).all():
        raise FloatingPointError(
            "Metal resampling could not find finite triangle weights"
        )
    return ResamplingStencil(indices, weights)
