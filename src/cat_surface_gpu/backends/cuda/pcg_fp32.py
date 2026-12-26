"Capture FP32 PCG into a CUDA graph using fixed workspaces."

from functools import lru_cache
import numpy as np

from cat_surface_gpu._kernels import load_kernel


@lru_cache(maxsize=8)
def _get_pcg_kernels(device):
    "Cache matrix, preconditioner, and vector update kernels per device."
    import cupy as cp

    module = cp.RawModule(
        code=load_kernel(__package__, "pcg_fp32.cuh"),
        options=("--std=c++11", "--fmad=false"),
    )
    return tuple(
        module.get_function(name)
        for name in (
            "apply_membrane_hessian",
            "apply_preconditioner",
            "update_solution_residual",
            "update_direction",
        )
    )


class FixedPCG:
    "Use private mutable input buffers and return results independent of reused workspaces."

    def __init__(self, shape, mu, identity_weight, iterations):
        import cupy as cp

        self.cp = cp
        self.shape = shape
        self.height, self.width = shape[1:]
        self.count = self.height * self.width
        self.blocks = (self.count + 255) // 256
        self.mu = float(mu)
        self.identity_weight = float(identity_weight)
        self.diagonal = 4.0 * self.mu + self.identity_weight
        self.iterations = int(iterations)
        self.kernels = _get_pcg_kernels(cp.cuda.Device().id)
        self.hessian = cp.empty((3, self.height, self.width), dtype=cp.float32)
        self.rhs = cp.empty(shape, dtype=cp.float32)
        self.solution = cp.empty_like(self.rhs)
        self.residual = cp.empty_like(self.rhs)
        self.preconditioned = cp.empty_like(self.rhs)
        self.direction = cp.empty_like(self.rhs)
        self.applied = cp.empty_like(self.rhs)
        self.product = cp.empty_like(self.rhs)
        self.dot, self.next_dot, self.denominator, self.step, self.beta = (
            cp.empty((), dtype=cp.float32) for _ in range(5)
        )
        # Keep reduction scratch memory exclusive to this graph to prevent memory-pool reuse.
        self.pool = cp.cuda.MemoryPool()
        self.graph = None

    def _precondition(self):
        self.kernels[1](
            (self.blocks,),
            (256,),
            (
                self.residual[0],
                self.residual[1],
                *self.hessian,
                self.preconditioned[0],
                self.preconditioned[1],
                np.int32(self.count),
                np.float32(self.diagonal),
            ),
        )

    def _dot(self, left, right, output):
        self.cp.multiply(left, right, out=self.product)
        self.cp.sum(self.product, dtype=self.cp.float32, out=output)

    def _launch(self):
        "Preserve the original multiplication, summation, scalar division, and PCG update order."
        cp = self.cp
        self.solution.fill(0)
        cp.copyto(self.residual, self.rhs)
        self._precondition()
        cp.copyto(self.direction, self.preconditioned)
        self._dot(self.residual, self.preconditioned, self.dot)
        for completed in range(1, self.iterations + 1):
            self.kernels[0](
                (self.blocks,),
                (256,),
                (
                    self.direction[0],
                    self.direction[1],
                    *self.hessian,
                    self.applied[0],
                    self.applied[1],
                    np.int32(self.height),
                    np.int32(self.width),
                    np.float32(self.mu),
                    np.float32(self.identity_weight),
                ),
            )
            self._dot(self.direction, self.applied, self.denominator)
            cp.maximum(self.denominator, 1e-30, out=self.denominator)
            cp.divide(self.dot, self.denominator, out=self.step)
            self.kernels[2](
                (self.blocks,),
                (256,),
                (
                    self.solution[0],
                    self.solution[1],
                    self.residual[0],
                    self.residual[1],
                    self.direction[0],
                    self.direction[1],
                    self.applied[0],
                    self.applied[1],
                    self.step,
                    np.int32(self.count),
                ),
            )
            if completed == self.iterations:
                break
            self._precondition()
            self._dot(self.residual, self.preconditioned, self.next_dot)
            cp.maximum(self.dot, 1e-30, out=self.beta)
            cp.divide(self.next_dot, self.beta, out=self.beta)
            self.kernels[3](
                (self.blocks,),
                (256,),
                (
                    self.direction[0],
                    self.direction[1],
                    self.preconditioned[0],
                    self.preconditioned[1],
                    self.beta,
                    np.int32(self.count),
                ),
            )
            cp.copyto(self.dot, self.next_dot)

    def solve(self, hessian, rhs):
        "Record fixed dependencies; refresh inputs on each replay and return an independent result."
        cp = self.cp
        cp.copyto(self.hessian, hessian)
        cp.copyto(self.rhs, rhs)
        if self.graph is None:
            stream = cp.cuda.Stream(non_blocking=True)
            ready = cp.cuda.get_current_stream().record()
            with stream, cp.cuda.using_allocator(self.pool.malloc):
                stream.wait_event(ready)
                self._launch()
                stream.synchronize()
                stream.begin_capture()
                self._launch()
                self.graph = stream.end_capture()
            self.stream = stream
        self.graph.launch(cp.cuda.get_current_stream())
        return self.solution.copy(), self.iterations


@lru_cache(maxsize=8)
def _workspace(device, stream, shape, mu, identity_weight, iterations):
    "Bound cache entries by device, grid shape, and original solver parameters."
    return FixedPCG(shape, mu, identity_weight, iterations)


def solve_fixed_pcg(hessian, rhs, mu, identity_weight, iterations):
    "Handle only fixed-iteration CUDA solves without mid-run convergence checks."
    import cupy as cp

    return _workspace(
        cp.cuda.Device().id,
        cp.cuda.get_current_stream().ptr,
        tuple(rhs.shape),
        float(mu),
        float(identity_weight),
        int(iterations),
    ).solve(hessian, rhs)
