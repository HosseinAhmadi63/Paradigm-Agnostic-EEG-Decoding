"""Fast, reusable linear interpolation from electrodes to 32x32 scalp grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from paeeg.constants import TOPOMAP_FRAME_SAMPLES, TOPOMAP_GRID_SIZE


def _fit_sphere_center(points: np.ndarray) -> np.ndarray:
    """Least-squares sphere centre for electrode coordinates."""
    design = np.column_stack([2.0 * points, np.ones(len(points))])
    target = np.square(points).sum(axis=1)
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    center = solution[:3]
    if not np.all(np.isfinite(center)):
        center = np.zeros(3, dtype=np.float64)
    return center


def project_positions_to_2d(positions_3d: np.ndarray) -> np.ndarray:
    """Project 3-D electrode coordinates to a normalized azimuthal scalp plane.

    A least-squares sphere centre is estimated from the available electrodes,
    then an azimuthal-equidistant projection is applied around the vertex.
    """
    positions = np.asarray(positions_3d, dtype=np.float64)
    valid = np.isfinite(positions).all(axis=1)
    if valid.sum() < 4:
        raise ValueError("At least four valid electrode positions are required.")
    valid_positions = positions[valid]
    center = _fit_sphere_center(valid_positions)
    centered = valid_positions - center
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    unit = centered / np.maximum(norms, np.finfo(float).eps)
    azimuth = np.arctan2(unit[:, 1], unit[:, 0])
    radius = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    xy_valid = np.column_stack([radius * np.cos(azimuth), radius * np.sin(azimuth)])
    xy_valid /= np.max(np.linalg.norm(xy_valid, axis=1)) + np.finfo(float).eps
    xy = np.full((len(positions), 2), np.nan, dtype=np.float64)
    xy[valid] = xy_valid
    return xy


def interpolation_matrix(positions_2d: np.ndarray, grid_size: int = TOPOMAP_GRID_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Create a linear barycentric interpolation matrix and scalp mask."""
    positions = np.asarray(positions_2d, dtype=np.float64)
    valid_indices = np.flatnonzero(np.isfinite(positions).all(axis=1))
    valid_positions = positions[valid_indices]
    if len(valid_positions) < 4:
        raise ValueError("Insufficient valid positions for Delaunay interpolation.")

    axis = np.linspace(-1.0, 1.0, grid_size)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    scalp_mask = np.square(points).sum(axis=1) <= 1.0

    triangulation = Delaunay(valid_positions)
    simplex = triangulation.find_simplex(points)
    matrix = np.zeros((len(points), len(positions)), dtype=np.float32)

    inside_hull = simplex >= 0
    rows = np.flatnonzero(inside_hull & scalp_mask)
    if len(rows):
        simplices = simplex[rows]
        transforms = triangulation.transform[simplices]
        delta = points[rows] - transforms[:, 2]
        bary = np.einsum("nij,nj->ni", transforms[:, :2], delta)
        weights = np.column_stack([bary, 1.0 - bary.sum(axis=1)])
        vertices = triangulation.simplices[simplices]
        for corner in range(3):
            matrix[rows, valid_indices[vertices[:, corner]]] = weights[:, corner]

    # Linear interpolation is undefined inside the head but outside the convex hull.
    # Use the closest sensor only for this narrow edge region; outside the scalp is zero.
    edge_rows = np.flatnonzero(scalp_mask & ~inside_hull)
    if len(edge_rows):
        tree = cKDTree(valid_positions)
        _, nearest = tree.query(points[edge_rows], k=1)
        matrix[edge_rows, valid_indices[nearest]] = 1.0

    return matrix, scalp_mask.reshape(grid_size, grid_size)


@dataclass
class TopomapProjector:
    positions_3d: np.ndarray
    frame_samples: int = TOPOMAP_FRAME_SAMPLES
    grid_size: int = TOPOMAP_GRID_SIZE

    def __post_init__(self) -> None:
        self.positions_2d = project_positions_to_2d(self.positions_3d)
        self.matrix, self.scalp_mask = interpolation_matrix(self.positions_2d, self.grid_size)

    def transform_epoch(self, epoch: np.ndarray) -> np.ndarray:
        """Convert one CxT epoch to frames x 1 x grid x grid."""
        epoch = np.asarray(epoch, dtype=np.float32)
        n_frames = epoch.shape[-1] // self.frame_samples
        if n_frames < 1:
            raise ValueError("Epoch is shorter than one topomap frame.")
        trimmed = epoch[:, : n_frames * self.frame_samples]
        frames = trimmed.reshape(epoch.shape[0], n_frames, self.frame_samples).mean(axis=-1).T
        grids = frames @ self.matrix.T
        grids = grids.reshape(n_frames, self.grid_size, self.grid_size)
        grids[:, ~self.scalp_mask] = 0.0
        return grids[:, None].astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.stack([self.transform_epoch(epoch) for epoch in X], axis=0)
