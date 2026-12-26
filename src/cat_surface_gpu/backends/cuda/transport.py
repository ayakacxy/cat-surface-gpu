"Fuse 5-channel DARTEL derivative sampling and Jacobian accumulation."

from functools import lru_cache
import numpy as np

from cat_surface_gpu._kernels import load_kernel

SOURCE = load_kernel(__package__, "transport.cuh")


@lru_cache(maxsize=8)
def _kernel(device):
    "Cache the 5-channel sampling kernel per device with implicit FMA disabled."
    import cupy as cp

    return cp.RawModule(
        code=SOURCE, options=("--std=c++11", "--fmad=false")
    ).get_function("transport_accumulate")


def transport_accumulate(gradient, hessian, mapping, jacobian):
    "Read inputs only and write to separate outputs to avoid read/write races."
    import cupy as cp

    height, width = gradient.shape[1:]
    out_gradient = cp.empty_like(gradient)
    out_hessian = cp.empty_like(hessian)
    _kernel(cp.cuda.Device().id)(
        ((height * width + 255) // 256,),
        (256,),
        (
            gradient,
            hessian,
            mapping,
            jacobian,
            np.int32(height),
            np.int32(width),
            out_gradient,
            out_hessian,
        ),
    )
    return out_gradient, out_hessian
