"Fuse FP32 rotation and closest-face cost while keeping search control on CPU."

from functools import lru_cache
import numpy as np

from cat_surface_gpu._kernels import load_kernel


@lru_cache(maxsize=8)
def _kernel(device):
    "Cache fused rotation cost kernel per device."
    import cupy as cp

    return cp.RawKernel(
        load_kernel(__package__, "rotation_fp32.cuh"),
        "costs",
        options=("--std=c++11", "--fmad=false"),
    )


class RotationCosts:
    "Keep fixed points, features, faces, and spatial index on GPU during search."

    def __init__(
        self,
        points,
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
    ):
        import cupy as cp

        self.points = cp.asarray(points, dtype=cp.float32)
        self.arrays = tuple(
            cp.asarray(a, dtype=cp.float32)
            for a in (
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
            )
        )
        self.indices = (
            cp.asarray(offsets, dtype=cp.int32),
            cp.asarray(candidates, dtype=cp.int32),
        )
        self.scale, self.grid = np.float32(scale), np.int32(grid)

    def __call__(self, matrices):
        import cupy as cp

        matrix = cp.asarray(
            np.ascontiguousarray(matrices, dtype=np.float32).reshape(-1, 3, 3)
        )
        errors = cp.empty((len(matrix), len(self.points)), cp.float32)
        _kernel(cp.cuda.Device().id)(
            ((errors.size + 127) // 128,),
            (128,),
            (
                self.points,
                matrix,
                *self.arrays,
                *self.indices,
                self.scale,
                self.grid,
                np.int32(self.indices[1].size),
                np.int32(len(self.points)),
                np.int32(len(matrix)),
                errors,
            ),
        )
        result = cp.asnumpy(cp.sum(errors, axis=1)).astype(np.float64)
        if not np.isfinite(result).all():
            raise FloatingPointError("CAT CUDA rotation produced non-finite costs")
        return result
