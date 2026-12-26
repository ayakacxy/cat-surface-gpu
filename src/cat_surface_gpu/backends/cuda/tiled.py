"Execute order-preserving spherical smoothing using shared-memory dependency closures and CUDA graphs."

from functools import lru_cache
import hashlib
import os
from threading import RLock

import numpy as np

from cat_surface_gpu._kernels import load_kernel


def enabled():
    "Enable integrated optimizations by default while allowing explicit fallback to the original CUDA implementation for diagnostics."
    value = os.environ.get("CAT_SURFACE_CUDA_OPTIMIZED", "1")
    if value not in ("0", "1"):
        raise ValueError("CAT_SURFACE_CUDA_OPTIMIZED must be 0 or 1")
    return value == "1"


@lru_cache(maxsize=8)
def _kernel(device):
    "Compile kernels per device without fast-math changes to numerical semantics."
    import cupy as cp

    kernel = cp.RawKernel(
        load_kernel(__package__, "tiled.cuh"),
        "tiled",
        options=("--std=c++11", "--fmad=false"),
    )
    kernel.compile()
    return kernel


class TiledPlan:
    "Plan retains only fixed integer tables; coordinates and scratch buffers are allocated per call."

    def __init__(self, faces, topology):
        import cupy as cp
        from cat_surface_gpu.templates import fixed_dependency_tables

        arrays = fixed_dependency_tables(faces, topology)
        self.tables = tuple(cp.asarray(a) for a in arrays)
        ids, triangles, counts, owned, offsets, rings = arrays
        self.dimensions = tuple(
            np.int32(x)
            for x in (
                ids.shape[1],
                triangles.shape[2],
                owned.shape[1],
                offsets.shape[1] - 1,
                rings.shape[2],
            )
        )
        self.blocks = ids.shape[0]
        self.kernel = _kernel(cp.cuda.Device().id)
        self.ready = cp.cuda.get_current_stream().record()

    def smooth(
        self, points, iterations, *, selected=None, strength=1.0, distance=False
    ):
        "Replay in batches, bridging caller and capture streams via events without cross-block barriers."
        import cupy as cp

        count = max(0, int(iterations) - 1)
        if not count:
            return
        caller = cp.cuda.get_current_stream()
        caller.wait_event(self.ready)
        selected = (
            cp.ones(len(points), cp.int8)
            if selected is None
            else cp.asarray(selected, dtype=cp.int8)
        )
        scratch = cp.empty_like(points)
        ids, triangles, counts, owned, offsets, rings = self.tables

        def step(source, destination):
            self.kernel(
                (self.blocks,),
                (128,),
                (
                    source,
                    ids,
                    triangles,
                    counts,
                    owned,
                    offsets,
                    rings,
                    selected,
                    np.float64(strength),
                    destination,
                    *self.dimensions,
                    np.int32(distance),
                ),
                shared_mem=int(self.dimensions[0]) * 12,
            )

        stream = cp.cuda.Stream(non_blocking=True)
        stream.wait_event(caller.record())
        batch = min(250, count - count % 2)
        with stream:
            if batch:
                stream.begin_capture()
                for _ in range(batch // 2):
                    step(points, scratch)
                    step(scratch, points)
                graph = stream.end_capture()
                for _ in range(count // batch):
                    graph.launch(stream)
                count %= batch
            for _ in range(count // 2):
                step(points, scratch)
                step(scratch, points)
            if count % 2:
                step(points, scratch)
                cp.copyto(points, scratch)
        # Wait for completion before freeing the captured graph and private buffers, including non-default caller streams.
        stream.synchronize()


_PLANS = {}
_PLAN_LOCK = RLock()


def get_plan(faces, topology):
    "Bound resident topology cache size by connectivity, color order, and device."
    import cupy as cp

    digest = hashlib.sha256()
    for array in (
        faces,
        topology.neighbours,
        topology.neighbour_mask,
        topology.incident_faces,
        topology.incident_mask,
        *topology.color_groups,
    ):
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
    key = (cp.cuda.Device().id, digest.digest())
    with _PLAN_LOCK:
        if key not in _PLANS:
            if len(_PLANS) >= 2:
                _PLANS.pop(next(iter(_PLANS)))
            _PLANS[key] = TiledPlan(faces, topology)
        return _PLANS[key]
