"Independent CuPy implementation of official CAT ``surf_to_sphere``."

from __future__ import annotations

from functools import lru_cache
import time

import numpy as np

from cat_surface_gpu._kernels import load_kernel
from cat_surface_gpu.parameters import Surf2SphereParameters
from cat_surface_gpu.geometry import surface_area
from cat_surface_gpu.topology import SurfaceTopology, build_surface_topology


def _cupy():
    "Lazily import CuPy so CPU numerical utility tests do not require CUDA."

    import cupy as cp

    return cp


@lru_cache(maxsize=1)
def _kernels():
    "Compile and cache CUDA kernels implementing the official formulas in this module."

    cp = _cupy()
    module = cp.RawModule(
        code=load_kernel(__package__, "surf2sphere.cuh"),
        options=("--std=c++11",),
        name_expressions=(
            "distance_smoothing",
            "inflate_points",
            "areal_smoothing",
            "normalize_radius",
        ),
    )
    return tuple(
        module.get_function(name)
        for name in (
            "distance_smoothing",
            "inflate_points",
            "areal_smoothing",
            "normalize_radius",
        )
    )


def _device_topology(topology: SurfaceTopology):
    "Upload topology tables reused across a run to the current CUDA device."

    cp = _cupy()
    return {
        "neighbours": cp.asarray(topology.neighbours, dtype=cp.int32),
        "degree": cp.asarray(topology.degree, dtype=cp.int32),
        "incident_faces": cp.asarray(topology.incident_faces, dtype=cp.int32),
        "incident_degree": cp.asarray(
            topology.incident_mask.sum(axis=1), dtype=cp.int32
        ),
        "groups": tuple(
            cp.asarray(group, dtype=cp.int32) for group in topology.color_groups
        ),
    }


def _launch_groups(
    kernel,
    groups,
    prefix_arguments: tuple,
    suffix_arguments: tuple = (),
) -> None:
    "Run in-place updates by independent-set color groups."

    threads = 256
    for group in groups:
        size = int(group.size)
        if size == 0:
            continue
        kernel(
            ((size + threads - 1) // threads,),
            (threads,),
            (*prefix_arguments, group, np.int32(size), *suffix_arguments),
        )


def _distance_smoothing(
    points,
    device_topology: dict,
    *,
    iterations: int,
    strength: float,
    selected=None,
) -> None:
    "Run official Manhattan-distance-weighted in-place smoothing."

    cp = _cupy()
    if "tiled_plan" in device_topology:
        device_topology["tiled_plan"].smooth(
            points, iterations, selected=selected, strength=strength, distance=True
        )
        return
    distance_kernel, _, _, _ = _kernels()
    if selected is None:
        selected = cp.zeros(points.shape[0], dtype=cp.int8)
        use_selected = 0
    else:
        selected = cp.asarray(selected, dtype=cp.int8)
        use_selected = 1
    for _ in range(1, iterations):
        _launch_groups(
            distance_kernel,
            device_topology["groups"],
            (
                points,
                device_topology["neighbours"],
                device_topology["degree"],
                selected,
                np.int32(use_selected),
            ),
            (
                np.int32(device_topology["neighbours"].shape[1]),
                np.float64(strength),
            ),
        )


def _face_and_vertex_areas(points, faces):
    "Compute official face areas and one-third vertex areas on the device."

    cp = _cupy()
    triangles = points[faces]
    cross = cp.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    areas = 0.5 * cp.sqrt(cp.sum(cross.astype(cp.float64) ** 2, axis=1))
    areas = cp.where(cp.isfinite(areas), areas, 0.0)
    vertex = cp.zeros(points.shape[0], dtype=cp.float64)
    contribution = areas / 3.0
    for column in range(3):
        cp.add.at(vertex, faces[:, column], contribution)
    return areas, vertex


def _distortion_selection(
    points,
    reference,
    current_areas,
    reference_areas,
    device_topology: dict,
    current_surface_area,
    reference_surface_area,
    threshold: float,
):
    "Select finger-artifact vertices using the official compression/stretch criteria."

    cp = _cupy()
    neighbours = device_topology["neighbours"]
    degree = device_topology["degree"]
    slots = cp.arange(neighbours.shape[1], dtype=cp.int32)[None, :]
    mask = slots < degree[:, None]
    current_delta = points[neighbours] - points[:, None, :]
    reference_delta = reference[neighbours] - reference[:, None, :]
    current_distance = cp.sqrt(cp.sum(current_delta.astype(cp.float64) ** 2, axis=2))
    reference_distance = cp.sqrt(
        cp.sum(reference_delta.astype(cp.float64) ** 2, axis=2)
    )
    valid = mask & (reference_distance > 0.0)
    ratios = cp.where(
        valid, current_distance / cp.maximum(reference_distance, 1.0e-30), 0.0
    )
    maximum_linear = ratios.max(axis=1).astype(cp.float32)
    area_ratio = cp.where(
        current_areas > 0.0,
        reference_areas / cp.maximum(current_areas, 1.0e-30),
        cp.where(reference_areas != 0.0, 10000.0, 1.0),
    )
    area_ratio = cp.maximum(area_ratio, 1.0e-8).astype(cp.float32)
    surface_ratio = (current_surface_area / reference_surface_area).astype(cp.float32)
    compression = maximum_linear * area_ratio * surface_ratio
    neighbour_values = cp.where(mask, compression[neighbours], 0.0)
    average = (compression + neighbour_values.sum(axis=1)) / (
        degree.astype(cp.float32) + 1.0
    )
    return (average > cp.float32(threshold)).astype(cp.int8)


def _inflate_stage(
    points,
    faces,
    device_topology: dict,
    *,
    cycles: int,
    regular_strength: float,
    regular_iterations: int,
    inflation_factor: float,
    distortion_threshold: float,
    finger_strength: float,
    finger_iterations: int,
) -> None:
    "Execute official ``inflate_surface_and_smooth_fingers`` step by step."

    cp = _cupy()
    _, inflate_kernel, _, _ = _kernels()
    reference = points.copy()
    spans = cp.maximum(reference.max(axis=0) - reference.min(axis=0), 1.0e-20)
    points -= points.mean(axis=0, dtype=cp.float64).astype(cp.float32)
    reference_face_areas, reference_areas = _face_and_vertex_areas(reference, faces)
    reference_surface_area = reference_face_areas.sum(dtype=cp.float64)
    threads = 256
    blocks = (points.shape[0] + threads - 1) // threads
    for cycle in range(cycles + 1):
        if cycle < cycles:
            _distance_smoothing(
                points,
                device_topology,
                iterations=regular_iterations,
                strength=regular_strength,
            )
            inflate_kernel(
                (blocks,),
                (threads,),
                (
                    points,
                    np.int32(points.shape[0]),
                    np.float64(spans[0].item()),
                    np.float64(spans[1].item()),
                    np.float64(spans[2].item()),
                    np.float64(inflation_factor - 1.0),
                ),
            )
        current_face_areas, current_areas = _face_and_vertex_areas(points, faces)
        selected = _distortion_selection(
            points,
            reference,
            current_areas,
            reference_areas,
            device_topology,
            current_face_areas.sum(dtype=cp.float64),
            reference_surface_area,
            distortion_threshold,
        )
        if cycle < cycles and finger_iterations > 0:
            _distance_smoothing(
                points,
                device_topology,
                iterations=finger_iterations,
                strength=finger_strength,
                selected=selected,
            )


def _ellipsoid_to_sphere_device(points, desired_surface_area: float) -> None:
    "Project ellipsoid to an equal-area sphere on the device."

    cp = _cupy()
    axes = (cp.abs(points.min(axis=0)) + cp.abs(points.max(axis=0))) * 0.5
    axes = cp.maximum(axes, 1.0e-20)
    factors = cp.sqrt(cp.sum((points.astype(cp.float64) / axes[None, :]) ** 2, axis=1))
    factors = cp.where(factors != 0.0, factors, 1.0)
    radius = np.sqrt(float(desired_surface_area) / (4.0 * np.pi))
    converted = points.astype(cp.float64) / factors[:, None]
    converted *= radius / axes[None, :]
    points[...] = converted.astype(cp.float32)


def _areal_smoothing(points, faces, device_topology: dict, iterations: int) -> None:
    "Run official area-weighted smoothing and restore initial max radius every 1000 iterations."

    cp = _cupy()
    _, _, areal_kernel, normalize_kernel = _kernels()
    radius = cp.sqrt(cp.sum(points.astype(cp.float64) ** 2, axis=1)).max().item()
    threads = 256
    blocks = (points.shape[0] + threads - 1) // threads
    max_incident = np.int32(device_topology["incident_faces"].shape[1])
    if "tiled_plan" in device_topology:
        completed = 0
        while completed < iterations - 1:
            count = min(1000, iterations - 1 - completed)
            device_topology["tiled_plan"].smooth(points, count + 1)
            completed += count
            if completed % 1000 == 0:
                normalize_kernel(
                    (blocks,),
                    (threads,),
                    (points, np.int32(len(points)), np.float64(radius)),
                )
        return
    for iteration in range(1, iterations):
        _launch_groups(
            areal_kernel,
            device_topology["groups"],
            (
                points,
                faces,
                device_topology["incident_faces"],
                device_topology["incident_degree"],
            ),
            (max_incident,),
        )
        if iteration % 1000 == 0:
            normalize_kernel(
                (blocks,),
                (threads,),
                (points, np.int32(points.shape[0]), np.float64(radius)),
            )


def surf_to_sphere_cupy(
    vertices: np.ndarray,
    faces: np.ndarray,
    parameters: Surf2SphereParameters | None = None,
    topology: SurfaceTopology | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    "Run independent CuPy sphere generation with official stages, parameters, and formulas."

    cp = _cupy()
    parameters = parameters or Surf2SphereParameters()
    points_host = np.ascontiguousarray(vertices, dtype=np.float32)
    faces_host = np.ascontiguousarray(faces, dtype=np.int32)
    topology = topology or build_surface_topology(faces_host, points_host.shape[0])
    desired_area = surface_area(points_host, faces_host)
    points = cp.asarray(points_host)
    faces_device = cp.asarray(faces_host)
    device_topology = _device_topology(topology)
    from cat_surface_gpu.backends.cuda.tiled import enabled, get_plan

    if enabled():
        device_topology["tiled_plan"] = get_plan(faces_host, topology)
    factor = faces_host.shape[0] / 350000.0 if faces_host.shape[0] > 350000 else 1.0
    stages = (
        (1, "low_smooth", 1, 0.2, round(factor * 50), 1.0, 3.0, 1.0, 0),
        (2, "inflate", 2, 1.0, round(factor * 30), 1.4, 3.0, 1.0, 30),
        (3, "very_inflate", 4, 1.0, round(factor * 30), 1.1, 3.0, 1.0, 0),
        (4, "high_smooth", 6, 1.0, round(factor * 60), 1.6, 3.0, 1.0, 60),
        (5, "ellipsoid", 6, 1.0, round(factor * 50), 1.4, 4.0, 1.0, 60),
    )
    timings: dict[str, float] = {}
    cp.cuda.get_current_stream().synchronize()
    total_started = time.perf_counter()
    for (
        stage_index,
        name,
        cycles,
        regular_strength,
        regular_iterations,
        inflation_factor,
        distortion_threshold,
        finger_strength,
        finger_iterations,
    ) in stages:
        if stage_index > parameters.stop_at:
            break
        started = time.perf_counter()
        _inflate_stage(
            points,
            faces_device,
            device_topology,
            cycles=cycles,
            regular_strength=regular_strength,
            regular_iterations=regular_iterations,
            inflation_factor=inflation_factor,
            distortion_threshold=distortion_threshold,
            finger_strength=finger_strength,
            finger_iterations=finger_iterations,
        )
        cp.cuda.get_current_stream().synchronize()
        timings[name] = time.perf_counter() - started
    if parameters.stop_at > 4:
        started = time.perf_counter()
        _ellipsoid_to_sphere_device(points, desired_area)
        cp.cuda.get_current_stream().synchronize()
        timings["ellipsoid_projection"] = time.perf_counter() - started
    if parameters.areal_iterations:
        started = time.perf_counter()
        _areal_smoothing(
            points,
            faces_device,
            device_topology,
            parameters.areal_iterations,
        )
        cp.cuda.get_current_stream().synchronize()
        timings["areal_smoothing"] = time.perf_counter() - started
        started = time.perf_counter()
        _ellipsoid_to_sphere_device(points, desired_area)
        cp.cuda.get_current_stream().synchronize()
        timings["final_projection"] = time.perf_counter() - started
    timings["total"] = time.perf_counter() - total_started
    return np.ascontiguousarray(cp.asnumpy(points), dtype=np.float32), timings
