"""GIFTI surface I/O without native CAT binaries."""

from __future__ import annotations

from dataclasses import dataclass
import copy
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass(frozen=True)
class GiftiSurface:
    """Store surface vertices, triangles, and an optional reference GIFTI."""

    vertices: np.ndarray
    faces: np.ndarray
    reference: nib.gifti.GiftiImage | None = None

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices)
        faces = np.asarray(self.faces)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices array must have shape (N, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("faces array must have shape (M, 3)")
        if len(vertices) < 4 or len(faces) < 4:
            raise ValueError(
                "A closed surface requires at least 4 vertices and 4 triangles"
            )
        if not np.isfinite(vertices).all():
            raise ValueError("vertices array contains non-finite values")
        if not np.issubdtype(faces.dtype, np.integer):
            raise ValueError("triangle indices must be integers")
        if faces.size and (faces.min() < 0 or faces.max() >= vertices.shape[0]):
            raise ValueError("triangle indices are out of vertex bounds")
        if np.any(
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
        ):
            raise ValueError("triangles contain duplicate vertex indices")
        v0 = vertices[faces[:, 0]]
        e1 = vertices[faces[:, 1]] - v0
        e2 = vertices[faces[:, 2]] - v0
        with np.errstate(over="ignore", invalid="ignore"):
            normals = np.cross(e1, e2)
        zero_mask = (
            (normals[:, 0] == 0.0) & (normals[:, 1] == 0.0) & (normals[:, 2] == 0.0)
        )
        nonfinite_mask = ~np.isfinite(normals).all(axis=1)
        if vertices.dtype != np.float64 and (zero_mask.any() or nonfinite_mask.any()):
            # Re-check suspect faces in float64 to avoid false positives from float32 underflow/overflow.
            suspect = faces[zero_mask | nonfinite_mask]
            v64 = np.asarray(vertices, dtype=np.float64)
            s0 = v64[suspect[:, 0]]
            with np.errstate(over="ignore", invalid="ignore"):
                normals64 = np.cross(v64[suspect[:, 1]] - s0, v64[suspect[:, 2]] - s0)
            zero_count = int(np.count_nonzero(np.all(normals64 == 0.0, axis=1)))
            nonfinite_count = int(np.count_nonzero(~np.isfinite(normals64).all(axis=1)))
        else:
            zero_count = int(np.count_nonzero(zero_mask))
            nonfinite_count = int(np.count_nonzero(nonfinite_mask))
        if zero_count or nonfinite_count:
            raise ValueError(
                f"Mesh contains degenerate triangles: {zero_count} with zero area, "
                f"{nonfinite_count} with non-finite area; check input geometry or sphere output"
            )


def load_gifti_surface(path: str | Path) -> GiftiSurface:
    """Read GIFTI pointset and triangle arrays by NIFTI intent."""

    image = nib.load(str(path))
    if not isinstance(image, nib.gifti.GiftiImage):
        raise ValueError(f"Only GIFTI surface files are supported: {path}")
    pointset = image.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
    triangles = image.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
    if len(pointset) != 1 or len(triangles) != 1:
        raise ValueError(
            f"GIFTI must contain exactly one pointset and one triangle array: {path}"
        )
    return GiftiSurface(
        vertices=np.ascontiguousarray(pointset[0].data, dtype=np.float32),
        faces=np.ascontiguousarray(triangles[0].data),
        reference=image,
    )


def save_gifti_surface(
    surface: GiftiSurface,
    path: str | Path,
    *,
    reference: nib.gifti.GiftiImage | None = None,
) -> None:
    """Write a standard pointset/triangle GIFTI file using nibabel."""

    template = reference if reference is not None else surface.reference
    metadata = nib.gifti.GiftiMetaData()
    label_table = nib.gifti.GiftiLabelTable()
    if template is not None:
        metadata = template.meta
        label_table = template.labeltable
    point_array = nib.gifti.GiftiDataArray(
        np.ascontiguousarray(surface.vertices, dtype=np.float32),
        intent="NIFTI_INTENT_POINTSET",
        datatype="NIFTI_TYPE_FLOAT32",
    )
    triangle_array = nib.gifti.GiftiDataArray(
        np.ascontiguousarray(surface.faces, dtype=np.int32),
        intent="NIFTI_INTENT_TRIANGLE",
        datatype="NIFTI_TYPE_INT32",
    )
    if template is not None:
        points = template.get_arrays_from_intent("NIFTI_INTENT_POINTSET")
        triangles = template.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")
        if len(points) == 1:
            point_array.coordsys = copy.deepcopy(points[0].coordsys)
            point_array.meta = copy.deepcopy(points[0].meta)
        if len(triangles) == 1:
            triangle_array.coordsys = copy.deepcopy(triangles[0].coordsys)
            triangle_array.meta = copy.deepcopy(triangles[0].meta)
    output = nib.gifti.GiftiImage(
        meta=metadata,
        labeltable=label_table,
        darrays=[point_array, triangle_array],
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(destination))
