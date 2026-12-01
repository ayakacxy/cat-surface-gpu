"""Mapping between spherical features and the official 512x256 DARTEL sheet."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .resampling import (
    ResamplingStencil,
    apply_resampling_stencil,
    build_resampling_stencil,
    nearest_vertices_cpu,
)


@dataclass(frozen=True)
class SphereSheetMapping:
    """Store a reusable interpolation table from a fixed sphere to fixed sheet pixel centers."""

    faces: np.ndarray
    stencil: ResamplingStencil
    shape: tuple[int, int]


def sheet_unit_points(shape: tuple[int, int] = (512, 256)) -> np.ndarray:
    """Generate unit-sphere query points using the official pixel-center UV convention."""

    width, height = map(int, shape)
    x = (np.arange(width, dtype=np.float64) + 0.5) / width
    y = (np.arange(height, dtype=np.float64) + 0.5) / height
    u, v = np.meshgrid(x, y, indexing="xy")
    phi = u * (2.0 * np.pi)
    theta = v * np.pi
    points = np.stack(
        (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ),
        axis=-1,
    )
    return np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float32)


def build_sphere_sheet_mapping(
    sphere_vertices: np.ndarray,
    faces: np.ndarray,
    shape: tuple[int, int] = (512, 256),
) -> SphereSheetMapping:
    """Build closest triangles and barycentric weights once for a fixed sphere."""

    sphere = np.asarray(sphere_vertices, dtype=np.float64)
    lengths = np.linalg.norm(sphere, axis=1)
    unit_sphere = np.asarray(sphere / lengths[:, None], dtype=np.float32)
    targets = sheet_unit_points(shape)
    nearest = nearest_vertices_cpu(unit_sphere, targets, neighbours=4)
    stencil = build_resampling_stencil(
        unit_sphere,
        faces,
        targets,
        nearest_vertices=nearest,
    )
    return SphereSheetMapping(
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        stencil=stencil,
        shape=tuple(map(int, shape)),
    )


def apply_sphere_sheet_mapping(
    mapping: SphereSheetMapping,
    values: np.ndarray,
) -> np.ndarray:
    """Interpolate with a prebuilt map and normalize the sheet using the official convention."""

    mapped = apply_resampling_stencil(values, mapping.faces, mapping.stencil)
    minimum = float(mapped.min())
    maximum = float(mapped.max())
    width, height = mapping.shape
    return ((mapped - minimum) / (maximum - minimum)).reshape(height, width)


def map_sphere_values_to_sheet(
    sphere_vertices: np.ndarray,
    faces: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int] = (512, 256),
) -> np.ndarray:
    """Build a map and project a single set of vertex values onto a 2D sheet."""

    mapping = build_sphere_sheet_mapping(sphere_vertices, faces, shape)
    return apply_sphere_sheet_mapping(mapping, values)
