"""Dispatch sphere generation by device while preserving the original CUDA array interface."""

from .io import GiftiSurface
from .parameters import Surf2SphereParameters


def surf_to_sphere(
    vertices, faces, parameters=None, topology=None, *, device="cuda", progress=None
):
    """Validate inputs and outputs before invoking the explicitly selected compute backend."""
    from .runtime import resolve_device

    device = resolve_device(device)
    GiftiSurface(vertices, faces)
    parameters = parameters or Surf2SphereParameters()
    if topology is None:
        from .templates import fixed_surface_topology

        topology = fixed_surface_topology(faces, len(vertices))
    if device == "cpu":
        from .backends.cpu.surf2sphere import surf_to_sphere_cpu as compute
    elif device == "metal":
        from .backends.metal.surf2sphere import surf_to_sphere_metal as compute
    elif device == "cuda":
        from .backends.cuda.surf2sphere import surf_to_sphere_cupy as compute
    else:
        raise ValueError(
            "device must be auto, cpu, metal or cuda; select a CUDA device using its context"
        )
    if progress:
        progress(f"Surf2Sphere: {device} stages 1–{parameters.stop_at}")
        if parameters.stop_at >= 6:
            progress(
                f"Surf2Sphere: area smoothing ({parameters.areal_iterations - 1} sweeps)"
            )
    output, timings = compute(vertices, faces, parameters, topology)
    GiftiSurface(output, faces)
    return output, timings


def surf_to_sphere_cupy(
    vertices, faces, parameters=None, topology=None, *, progress=None
):
    """Preserve the v0.2 CUDA calling convention using the active CUDA context."""
    return surf_to_sphere(
        vertices, faces, parameters, topology, device="cuda", progress=progress
    )
