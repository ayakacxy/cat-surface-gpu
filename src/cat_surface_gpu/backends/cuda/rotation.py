"Fuse face lookup, closest-point interpolation, and pointwise squared error for initial rotation."

from functools import lru_cache
import numpy as np

from cat_surface_gpu._kernels import load_kernel

SOURCE = load_kernel(__package__, "rotation.cuh")


@lru_cache(maxsize=8)
def _kernel(device):
    "Cache fused kernels per device while preserving original floating-point precision."
    import cupy as cp

    return cp.RawModule(
        code=SOURCE, options=("--std=c++11", "--fmad=false")
    ).get_function("rotation_errors")


def rotation_errors(
    rotated,
    source,
    values,
    triangles,
    edge_a,
    edge_b,
    normals,
    normal_sq,
    xx,
    xy,
    yy,
    offsets,
    candidates,
    scale,
    grid,
    start,
    stop,
):
    "Return pointwise errors using existing chunking and original CuPy reductions."
    import cupy as cp

    angles, total = rotated.shape[:2]
    chunk = stop - start
    errors = cp.empty((angles, chunk), dtype=cp.float64)
    _kernel(cp.cuda.Device().id)(
        ((angles * chunk + 127) // 128,),
        (128,),
        (
            rotated,
            source,
            values,
            triangles,
            edge_a,
            edge_b,
            normals,
            normal_sq,
            xx,
            xy,
            yy,
            offsets,
            candidates,
            np.float64(scale),
            np.int32(grid),
            np.int32(candidates.size),
            np.int32(total),
            np.int32(start),
            np.int32(chunk),
            np.int32(angles),
            errors,
        ),
    )
    return errors
