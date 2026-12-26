"Fused FP32 closest-face cost for Metal CAT initial rotation."

from functools import lru_cache
import numpy as np
from cat_surface_gpu._kernels import load_kernel
from .surf2sphere import _mlx

HEADER = load_kernel(__package__, "rotation_header.metal")
SOURCE = load_kernel(__package__, "rotation_cost.metal")


@lru_cache(maxsize=1)
def _kernel():
    mx = _mlx()
    return mx.fast.metal_kernel(
        name="cat_rotation_cost_reduce_fp32",
        input_names=[
            "points",
            "matrices",
            "source",
            "values",
            "triangles",
            "edge_a",
            "edge_b",
            "normals",
            "normal_sq",
            "xx",
            "xy",
            "yy",
            "offsets",
            "candidates",
            "scale_value",
            "settings",
        ],
        output_names=["partial"],
        header=HEADER,
        source=SOURCE,
        compile_options={"math_mode": "safe"},
    )


class RotationCosts:
    "Keep target geometry device-resident and return one scalar cost per angle to CPU."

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
        mx = _mlx()
        with mx.stream(mx.gpu):
            self.points = mx.array(np.asarray(points, dtype=np.float32))
            self.arrays = [
                mx.array(np.ascontiguousarray(a, dtype=np.float32))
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
            ]
            self.arrays.extend(
                [
                    mx.array(np.asarray(offsets, dtype=np.int32)),
                    mx.array(np.asarray(candidates, dtype=np.int32)),
                    mx.array([scale], mx.float32),
                    mx.array([grid], mx.int32),
                ]
            )
            mx.eval(self.points, self.arrays)

    def __call__(self, matrices):
        mx = _mlx()
        matrix = np.ascontiguousarray(matrices, dtype=np.float32).reshape(-1, 3, 3)
        groups = (len(self.points) + 127) // 128
        with mx.stream(mx.gpu):
            shape = (len(matrix), groups)
            partial = _kernel()(
                inputs=[self.points, mx.array(matrix), *self.arrays],
                output_shapes=[shape],
                output_dtypes=[mx.float32],
                grid=(shape[0] * groups * 128, 1, 1),
                threadgroup=(128, 1, 1),
                stream=mx.gpu,
            )[0]
            result = mx.sum(partial, axis=1)
            mx.eval(result)
            output = np.array(result).astype(np.float64)
        if not np.isfinite(output).all():
            raise FloatingPointError("CAT Metal rotation produced non-finite costs")
        return output
