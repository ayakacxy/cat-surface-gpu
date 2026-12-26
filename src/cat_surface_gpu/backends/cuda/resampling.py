"Build CUDA spherical resampling stencils using spatial buckets and four nearest neighbors."

from functools import lru_cache
import numpy as np
from numba import njit
from cat_surface_gpu._kernels import load_kernel
from cat_surface_gpu.backends.cuda.geometry import HEADER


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


@lru_cache(maxsize=8)
def _kernels(device):
    "Compile nearest-point and triangle projection kernels per device."
    import cupy as cp

    module = cp.RawModule(
        code=HEADER + "\n" + load_kernel(__package__, "resampling.cuh"),
        options=("--std=c++11", "--fmad=false"),
    )
    return module.get_function("nearest_points"), module.get_function("stencil_points")


def build_stencil(source, faces, target, topology=None):
    "Index current coordinates while reusing only fixed integer topology."
    import cupy as cp
    from cat_surface_gpu.resampling import ResamplingStencil, build_resampling_topology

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
        raise ValueError("CUDA resampling requires source (N>=4,3) and target (M,3)")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not faces.size
        or faces.min() < 0
        or faces.max() >= len(source)
    ):
        raise ValueError("CUDA resampling requires valid triangle indices")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("CUDA resampling coordinates must be finite")
    if not len(target):
        return ResamplingStencil(np.empty(0, np.int32), np.empty((0, 3), np.float64))
    origin = source.min(axis=0)
    span = float(np.max(source.max(axis=0) - origin))
    cell = np.float32(max(span, 1e-6) / 64)
    bins = np.clip(np.floor((source - origin) / cell), 0, 63).astype(np.int32)
    offsets, ordered = _pack(bins[:, 0] + 64 * (bins[:, 1] + 64 * bins[:, 2]))
    tables = (
        topology
        if topology is not None
        else build_resampling_topology(faces, len(source), binary_cache=True)
    )
    source_gpu, target_gpu = cp.asarray(source), cp.asarray(target)
    nearest = cp.empty((len(target), 4), cp.int32)
    indices = cp.empty(len(target), cp.int32)
    weights = cp.empty((len(target), 3), cp.float32)
    first, second = _kernels(cp.cuda.Device().id)
    blocks = ((len(target) + 127) // 128,)
    first(
        blocks,
        (128,),
        (
            source_gpu,
            target_gpu,
            cp.asarray(offsets),
            cp.asarray(ordered),
            cp.asarray(np.r_[origin, cell].astype(np.float32)),
            nearest,
            np.int32(len(target)),
        ),
    )
    second(
        blocks,
        (128,),
        (
            source_gpu,
            cp.asarray(faces),
            target_gpu,
            nearest,
            cp.asarray(tables.incident_faces),
            cp.asarray(tables.incident_counts),
            indices,
            weights,
            np.int32(len(target)),
            np.int32(tables.incident_faces.shape[1]),
        ),
    )
    indices, weights = cp.asnumpy(indices), cp.asnumpy(weights).astype(np.float64)
    if np.any(indices < 0) or not np.isfinite(weights).all():
        raise FloatingPointError(
            "CUDA resampling could not find finite triangle weights"
        )
    return ResamplingStencil(indices, weights)
