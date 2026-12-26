"""Standalone Python/CuPy CLI for sphere generation and registration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from . import __version__
from .io import GiftiSurface, load_gifti_surface, save_gifti_surface
from .parameters import Surf2SphereParameters, SurfWarpParameters
from .resampling import build_resampling_topology
from .surf2sphere import surf_to_sphere_cupy, surf_to_sphere
from .runtime import resolve_device, host_device_context
from .surfwarp import surfwarp_cupy
from .templates import fixed_surface_topology


def _common_options(parser: argparse.ArgumentParser) -> None:
    """Add runtime options shared by both entry points."""

    parser.add_argument(
        "--device", default="cuda", help="Device: auto, cpu, metal, cuda or cuda:N"
    )
    parser.add_argument(
        "--threads", type=int, default=8, help="Numba CPU threads (1-8)"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress messages"
    )
    parser.add_argument("--version", action="version", version=__version__)


def _cuda_device(name: str):
    """Select a real CUDA device only; raise a clear error if dependencies or devices are missing."""

    match = re.fullmatch(r"cuda(?::(\d+))?", name)
    if match is None:
        raise ValueError(
            "Full spherical pipeline requires CUDA; --device must be cuda or cuda:N"
        )
    try:
        import cupy as cp
    except ImportError as error:
        raise RuntimeError(
            "CuPy is not installed; install a CuPy package matching local CUDA"
        ) from error
    device_id = int(match.group(1) or 0)
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as error:
        raise RuntimeError(f"Failed to initialize CUDA: {error}") from error
    if device_id >= count:
        raise ValueError(
            f"CUDA device {device_id} does not exist; detected {count} device(s)"
        )
    return cp.cuda.Device(device_id)


def _setup(args, input_paths: tuple[Path, ...], output: Path):
    """Validate paths and thread count, and create a progress reporting function."""

    from numba import config, set_num_threads

    if not 1 <= args.threads <= min(8, config.NUMBA_NUM_THREADS):
        raise ValueError(
            f"--threads must be between 1 and {min(8, config.NUMBA_NUM_THREADS)}"
        )
    set_num_threads(args.threads)
    for path in input_paths:
        if not path.is_file():
            raise ValueError(f"Input file does not exist: {path}")
        if path.resolve() == output.resolve():
            raise ValueError("Output file cannot overwrite an input file")
    if output.suffix != ".gii":
        raise ValueError("Output file must use the .gii extension")

    def progress(message: str) -> None:
        if not args.quiet:
            print(f"[cat-surface-gpu] {message}", file=sys.stderr, flush=True)

    return progress


def _paired_surfaces(surface_path: Path, sphere_path: Path, name: str):
    """Validate paired anatomical and spherical meshes and warm the resampling topology cache."""

    surface = load_gifti_surface(surface_path)
    sphere = load_gifti_surface(sphere_path)
    if surface.vertices.shape != sphere.vertices.shape:
        raise ValueError(f"{name} surface and sphere have mismatched vertex counts")
    if not np.array_equal(surface.faces, sphere.faces):
        raise ValueError(
            f"{name} surface and sphere have mismatched triangle indices or order"
        )
    build_resampling_topology(surface.faces, len(surface.vertices), binary_cache=True)
    return surface, sphere


def surf2sphere_main(argv: list[str] | None = None) -> int:
    """Generate a sphere from an anatomical GIFTI surface; runs all stages by default."""

    parser = argparse.ArgumentParser(
        description="Generate a GIFTI sphere with Python/CuPy."
    )
    parser.add_argument("--input-surface", type=Path, required=True)
    parser.add_argument("--output-surface", type=Path, required=True)
    parser.add_argument(
        "--stop-at",
        type=int,
        default=10,
        help="Stop stage; values below 5 produce an intermediate surface",
    )
    _common_options(parser)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        parameters = Surf2SphereParameters(stop_at=args.stop_at)
        progress = _setup(args, (args.input_surface,), args.output_surface)
        progress("Reading surface and checking topology")
        surface = load_gifti_surface(args.input_surface)
        topology = fixed_surface_topology(surface.faces, len(surface.vertices))
        args.device = resolve_device(args.device)
        context = (
            _cuda_device(args.device)
            if args.device.startswith("cuda")
            else host_device_context(args.device)
        )
        compute = (
            surf_to_sphere_cupy if args.device.startswith("cuda") else surf_to_sphere
        )
        options = {} if args.device.startswith("cuda") else {"device": args.device}
        with context:
            vertices, timings = compute(
                surface.vertices,
                surface.faces,
                parameters,
                topology,
                **options,
                progress=progress,
            )
        save_gifti_surface(
            GiftiSurface(vertices, surface.faces, surface.reference),
            args.output_surface,
        )
        progress(f"Saved {args.output_surface}")
        print(
            json.dumps(
                {
                    "version": __version__,
                    "backend": "python-cupy",
                    "device": args.device,
                    "output_surface": str(args.output_surface),
                    "parameters": asdict(parameters),
                    "timings": timings,
                    "wall_seconds": time.perf_counter() - started,
                },
                indent=2,
            )
        )
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    return 0


def surfwarp_main(argv: list[str] | None = None) -> int:
    """Register a source sphere to a target sphere while preserving source vertex order."""

    parser = argparse.ArgumentParser(
        description="Register GIFTI surfaces with Python/CuPy DARTEL."
    )
    for name in (
        "source-surface",
        "source-sphere",
        "target-surface",
        "target-sphere",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    defaults = SurfWarpParameters()
    parser.add_argument("--steps", type=int, choices=(1, 2), default=defaults.steps)
    parser.add_argument("--runs", type=int, default=defaults.runs)
    parser.add_argument(
        "--rotate", action=argparse.BooleanOptionalAction, default=defaults.rotate
    )
    parser.add_argument(
        "--average",
        "--avg",
        action=argparse.BooleanOptionalAction,
        default=defaults.average,
    )
    parser.add_argument("--loop", type=int, default=defaults.loop)
    parser.add_argument(
        "--map-size",
        type=int,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=defaults.map_size,
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=defaults.iterations,
        help="DARTEL updates per schedule level",
    )
    parser.add_argument("--mu", type=float, default=defaults.mu)
    parser.add_argument("--mu-rate", type=float, default=defaults.mu_rate)
    parser.add_argument("--mu-change", type=int, default=defaults.mu_change)
    parser.add_argument(
        "--lm-regularization", type=float, default=defaults.lm_regularization
    )
    parser.add_argument("--curvature-fwhm", type=float, default=defaults.curvature_fwhm)
    parser.add_argument(
        "--solver-iterations",
        type=int,
        default=40,
        help="PCG maximum iterations; unused by FMG",
    )
    parser.add_argument("--solver-backend", choices=("pcg", "fmg"), default="pcg")
    parser.add_argument(
        "--pcg-check-interval",
        type=int,
        default=0,
        help="0 disables intermediate PCG convergence checks",
    )
    parser.add_argument("--rotation-point-chunk", type=int, default=16384)
    parser.add_argument("--rotation-max-iter", type=int, default=500)
    parser.add_argument("--no-rotation-refine", action="store_true")
    _common_options(parser)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        parameters = SurfWarpParameters(
            steps=args.steps,
            runs=args.runs,
            rotate=args.rotate,
            average=args.average,
            loop=args.loop,
            map_size=tuple(args.map_size),
            iterations=args.iterations,
            mu=args.mu,
            mu_rate=args.mu_rate,
            mu_change=args.mu_change,
            lm_regularization=args.lm_regularization,
            curvature_fwhm=args.curvature_fwhm,
        )
        inputs = (
            args.source_surface,
            args.source_sphere,
            args.target_surface,
            args.target_sphere,
        )
        progress = _setup(args, inputs, args.output)
        progress("Reading surfaces and checking paired meshes")
        source, source_sphere = _paired_surfaces(
            args.source_surface, args.source_sphere, "source"
        )
        target, target_sphere = _paired_surfaces(
            args.target_surface, args.target_sphere, "target"
        )
        args.device = resolve_device(args.device)
        context = (
            _cuda_device(args.device)
            if args.device.startswith("cuda")
            else host_device_context(args.device)
        )
        options = {} if args.device.startswith("cuda") else {"backend": args.device}
        with context:
            result = surfwarp_cupy(
                source.vertices,
                source_sphere.vertices,
                source.faces,
                target.vertices,
                target_sphere.vertices,
                target.faces,
                parameters,
                **options,
                solver_iterations=args.solver_iterations,
                solver_backend=args.solver_backend,
                rotation_point_chunk=args.rotation_point_chunk,
                rotation_refine=not args.no_rotation_refine,
                rotation_max_iter=args.rotation_max_iter,
                pcg_check_interval=args.pcg_check_interval,
                progress=progress,
            )
        save_gifti_surface(
            GiftiSurface(result.vertices, source.faces, source_sphere.reference),
            args.output,
        )
        progress(f"Saved {args.output}")
        print(
            json.dumps(
                {
                    "version": __version__,
                    "backend": "python-cupy",
                    "device": args.device,
                    "output": str(args.output),
                    "parameters": asdict(parameters),
                    "timings": result.timings,
                    "objectives": result.objectives,
                    "wall_seconds": time.perf_counter() - started,
                },
                indent=2,
            )
        )
    except (ValueError, RuntimeError, OSError) as error:
        parser.error(str(error))
    return 0
