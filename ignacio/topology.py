"""IGNACIO: topology reconstruction for moving wildfire marker fronts.

This is a Barber et al. (2009)-inspired *oriented planar arrangement*, NOT a
literal implementation of their sequential crossing-resolution algorithm.

A proposed marker step supplies oriented closed rings. Outer boundaries must
be counterclockwise (CCW), and inner boundaries of still-burnable islands must
be clockwise (CW): burned land lies to the left of each directed edge.

Algorithm
---------
1. Node all input linework at crossings (Shapely unary_union).
2. Polygonize the resulting planar graph into non-overlapping faces.
3. Classify each face using the sum of signed winding numbers of the
   *original oriented rings*. A positive winding count represents burned land.
4. Union selected faces with the previously accepted burned region, so
   topology repair cannot silently unburn land.
5. Extract true outer boundaries and holes; preserve geometric corners while
   inserting optional additional markers along edges.

This module does NOT perform temporal integration, physical barrier collision
handling, or the full edge-reversal/clipping algorithm described by Barber et
al. In ambiguous high-winding configurations, compare against independent
geometric references and consider a more sophisticated front-tracing method.

Recommended coordinate reference system: projected metric CRS (metres).

Requires: numpy, shapely 2.x (grid-snapped OverlayNG unions).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Literal, Sequence
from uuid import uuid4

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize_full, unary_union

logger = logging.getLogger(__name__)

Ring = tuple[np.ndarray, np.ndarray]


# Snap-rounding grid (m) for burned-geometry overlays. Plain unary_union on
# UTM-scale coordinates can return invalid output ("nested shells") when a
# swept sliver is ~1e-19 m^2; snap-rounded OverlayNG always returns valid
# geometry. 1 um changes burned area by well under 1e-4 m^2.
OVERLAY_GRID_M = 1e-6


def _robust_union(geoms):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return shapely.union_all(geoms, grid_size=OVERLAY_GRID_M)


def _robust_difference(a, b):
    return shapely.difference(a, b, grid_size=OVERLAY_GRID_M)


class MarkerTopologyError(ValueError):
    """Topology cannot be reconstructed reliably from the supplied linework."""


@dataclass
class TopologyBoundary:
    x: np.ndarray
    y: np.ndarray
    role: Literal["exterior", "hole", "fixed_barrier"]
    component_id: int
    active: bool = True

    def as_ring(self) -> Ring:
        return self.x.copy(), self.y.copy()


@dataclass
class TopologyResult:
    burned_geometry: object
    boundaries: list[TopologyBoundary]
    info: dict = field(default_factory=dict)

    @property
    def active_rings(self) -> list[Ring]:
        """Moving marker rings; fixed barrier boundaries are excluded."""
        return [boundary.as_ring() for boundary in self.boundaries
                if boundary.active]

    @property
    def exterior_rings(self) -> list[Ring]:
        return [boundary.as_ring() for boundary in self.boundaries
                if boundary.role == "exterior"]

    @property
    def interior_rings(self) -> list[Ring]:
        return [boundary.as_ring() for boundary in self.boundaries
                if boundary.role == "hole"]


def signed_area(x: np.ndarray, y: np.ndarray) -> float:
    """Signed ring area; positive for CCW in a metric XY coordinate system."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 3:
        raise MarkerTopologyError("A ring needs >=3 corresponding XY vertices")
    # Subtract one origin to reduce cancellation with large UTM coordinates.
    xx, yy = x - x[0], y - y[0]
    return float(0.5 * np.sum(xx * np.roll(yy, -1) -
                              yy * np.roll(xx, -1)))


def _clean_ring(ring: Ring) -> Ring:
    if len(ring) != 2:
        raise MarkerTopologyError("Each ring must contain (x, y) arrays")
    x, y = (np.asarray(a, dtype=float) for a in ring)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise MarkerTopologyError("Ring x and y must be matching 1-D arrays")
    if len(x) > 1 and x[0] == x[-1] and y[0] == y[-1]:
        x, y = x[:-1], y[:-1]
    if len(x) < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise MarkerTopologyError("Ring has <3 vertices or non-finite coordinates")
    if np.unique(np.column_stack((x, y)), axis=0).shape[0] < 3:
        raise MarkerTopologyError("Ring contains fewer than three distinct points")
    return x.copy(), y.copy()


def winding_number(px: float, py: float, ring: Ring) -> int:
    """Signed winding count around a point; CCW = +1, CW = -1.

    Only call with points strictly away from the input linework (e.g. the
    interior representative point of a planar face).
    """
    x, y = ring
    angles = np.arctan2(y - py, x - px)
    delta = np.diff(angles, append=angles[0])
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    return int(np.rint(float(np.sum(delta)) / (2.0 * np.pi)))


def _polygon_parts(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        parts: list[Polygon] = []
        for item in geom.geoms:
            parts.extend(_polygon_parts(item))
        return parts
    return []


def _validate_polygonal_geometry(geom, name: str) -> None:
    if geom is None:
        return
    if not geom.is_valid:
        raise MarkerTopologyError(f"{name} is invalid; refusing implicit repair")
    if not geom.is_empty and not _polygon_parts(geom):
        raise MarkerTopologyError(f"{name} has no polygonal components")


def _densify_boundary(boundary, spacing: float, min_vertices: int,
                      max_vertices: int) -> Ring:
    """Insert points along existing straight edges without moving corners."""
    xy = np.asarray(boundary.coords[:-1], dtype=float)
    if xy.shape[0] < 3:
        raise MarkerTopologyError("Extracted boundary has fewer than 3 vertices")

    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    perimeter = float(lengths.sum())
    if perimeter <= 0:
        raise MarkerTopologyError("Extracted boundary has no length")

    effective_spacing = min(spacing, perimeter / max(min_vertices, 3))
    counts = np.maximum(1, np.ceil(lengths / effective_spacing).astype(int))
    if int(counts.sum()) > max_vertices:
        raise MarkerTopologyError(
            f"Boundary requires {int(counts.sum())} markers, "
            f"limit={max_vertices}. Increase the limit or refine more locally."
        )

    points = []
    for start, edge, count in zip(xy, edges, counts):
        for j in range(int(count)):
            points.append(start + (j / count) * edge)
    result = np.asarray(points, dtype=float)
    return result[:, 0], result[:, 1]


def _save_diagnostic(rings: Sequence[Ring], debug_dir: str,
                     message: str, *, time_min: float | None,
                     linework=None, previous_geometry=None,
                     extra_geometries=None) -> Path:
    folder = Path(debug_dir)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"topology_{uuid4().hex[:10]}"
    if linework is not None:
        (folder / f"{stem}_noded.wkt").write_text(linework.wkt, encoding="utf-8")
    if previous_geometry is not None:
        (folder / f"{stem}_previous.wkt").write_text(
            previous_geometry.wkt, encoding="utf-8")
    for name, geom in (extra_geometries or {}).items():
        if geom is not None:
            (folder / f"{stem}_{name}.wkt").write_text(geom.wkt, encoding="utf-8")
    for i, (x, y) in enumerate(rings):
        xy = np.column_stack((x, y))
        (folder / f"{stem}_input_{i}.wkt").write_text(
            LineString(np.vstack((xy, xy[0]))).wkt, encoding="utf-8")
    (folder / f"{stem}_details.json").write_text(
        json.dumps({"time_min": time_min, "error": message}, indent=2),
        encoding="utf-8")
    return folder / f"{stem}_details.json"


def reconstruct_front_topology(
    rings: Sequence[Ring],
    spacing: float,
    n_vertices: int = 128,
    *,
    previous_geometry=None,
    swept_geometry=None,
    barrier_geometry=None,
    time_min: float | None = None,
    debug_dir: str = "marker_topology_debug",
    max_vertices: int = 20000,
    min_hole_area: float | None = None,
) -> TopologyResult:
    """Classify and reconstruct fire-front topology from directed linework.

    Parameters
    ----------
    rings : sequence of (x,y) arrays
        Oriented moving marker boundaries. Exteriors CCW; interior boundaries
        surrounding burnable islands CW. Do not pass stationary barrier rings
        as moving fronts.
    spacing : float
        Approximate maximum edge length between reconstructed markers (m).
    n_vertices : int
        Baseline vertex count for minimum boundary sampling.
    previous_geometry : Polygon | MultiPolygon | None
        The last ACCEPTED burned geometry. It is unioned with candidate burn to
        prevent unburning caused by numerical topology repair.
    swept_geometry : Polygon | MultiPolygon | None
        Area swept by the marker edges during this step. Faces it covers are
        burned regardless of winding number, which clips inverted merger-cusp
        loops (Barber et al. 2009, Fig. 9) while keeping true unburned
        islands (Fig. 10). Omit when marker identity is not preserved.
    barrier_geometry : Polygon | MultiPolygon | None
        Optional non-fuel mask for geometric clipping only. This does NOT
        resolve swept marker paths or prevent jumping across barriers.
        Holes entirely covered by the barrier are labeled fixed and excluded
        from the returned active marker rings; mixed holes are rejected.
    min_hole_area : float | None
        Unburned islands smaller than this (m^2) are treated as burned out:
        tiny CW input rings are dropped and tiny output holes are filled.
        Default ``spacing**2``. A pocket left at a merger neck shrinks every
        step while keeping its marker count, until its markers fold over each
        other and the noded graph can no longer be polygonized.

    Returns
    -------
    TopologyResult
        .burned_geometry: accurate hole-bearing Polygon/MultiPolygon
        .boundaries: marked exterior, active hole, fixed barrier boundaries
        .active_rings: (x,y) tuples suitable for the Richards integrator
        .info: diagnostic event counts and areas

    Note
    ----
    Winding-based face classification is not equivalent to Barber et al.'s
    complete directed edge-reversal/clipping algorithm. A self-crossing ring
    may contain an ambiguous negative-winding lobe; validate against known
    burned history or independent truth before relying on the classification.
    """
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be finite and > 0 metres")
    if n_vertices < 8 or max_vertices < 8:
        raise ValueError("n_vertices and max_vertices must both be >= 8")
    if not rings:
        raise MarkerTopologyError("At least one fire-front ring is required")
    _validate_polygonal_geometry(previous_geometry, "previous_geometry")
    _validate_polygonal_geometry(barrier_geometry, "barrier_geometry")
    _validate_polygonal_geometry(swept_geometry, "swept_geometry")

    if min_hole_area is None:
        min_hole_area = float(spacing) ** 2
    clean = []
    pruned_input_holes = 0
    pruned_hole_area = 0.0
    for ring in rings:
        ring = _clean_ring(ring)
        area = signed_area(*ring)
        if area < 0 and -area < min_hole_area:
            # A collapsing unburned pocket: let the enclosing exterior burn it.
            pruned_input_holes += 1
            pruned_hole_area += -area
            continue
        clean.append(ring)
    if not clean:
        raise MarkerTopologyError("All input rings were pruned as tiny holes")
    lines = [LineString(np.vstack((np.column_stack((x, y)), [x[0], y[0]])))
             for x, y in clean]
    if any(line.length <= 0 for line in lines):
        raise MarkerTopologyError("Zero-length front linework")

    n_self_cross = sum(not line.is_simple for line in lines)
    n_invalid = sum(not Polygon(np.column_stack(r)).is_valid for r in clean)
    n_pair_cross = sum(lines[i].intersects(lines[j])
                       for i in range(len(lines))
                       for j in range(i + 1, len(lines)))
    noded = None
    try:
        # unary_union performs intersection noding; polygonize_full produces
        # faces and reports unused linework. No buffer(0) geometry repair.
        noded = unary_union(lines)
        faces_gc, dangles, cuts, invalids = polygonize_full(noded)
        faces = list(faces_gc.geoms)
        if not faces:
            raise MarkerTopologyError("No closed faces after intersection noding")

        # Even a small dangling segment means that a candidate ring was not
        # faithfully represented in the planar arrangement.
        leftovers = float(dangles.length + cuts.length + invalids.length)
        if leftovers > 1e-8:
            raise MarkerTopologyError(
                f"Noded graph has {leftovers:.6g} m of dangling/cut/invalid "
                "linework; refusing to guess a burned region"
            )

        selected = []
        rejected_negative = 0
        for face in faces:
            sample = face.representative_point()
            w = sum(winding_number(sample.x, sample.y, ring)
                    for ring in clean)
            if w > 0:
                selected.append(face)
            elif w < 0:
                rejected_negative += 1

        if not selected:
            raise MarkerTopologyError(
                "No positively oriented burned faces. Check input ring "
                "orientation and inspect self-crossing loops."
            )

        candidate = _robust_union(selected)
        swept_added_area = 0.0
        if swept_geometry is not None and not swept_geometry.is_empty:
            # Barber's "burned on both sides" rule: a face the markers swept
            # across is burned even if its winding number is 0 (an inverted
            # merger-cusp loop). Genuine islands are never swept and survive.
            swept_added_area = float(_robust_difference(swept_geometry, candidate).area)
            candidate = _robust_union([candidate, swept_geometry])
        lost_area = 0.0
        if previous_geometry is not None and not previous_geometry.is_empty:
            lost_area = float(_robust_difference(previous_geometry, candidate).area)
            candidate = _robust_union([candidate, previous_geometry])

        # Fill output holes below min_hole_area before barrier clipping, so a
        # genuine non-fuel hole is cut back out by the barrier difference.
        pruned_output_holes = 0
        filled = []
        for poly in _polygon_parts(candidate):
            keep = []
            for interior in poly.interiors:
                hole_area = Polygon(interior).area
                if hole_area < min_hole_area:
                    pruned_output_holes += 1
                    pruned_hole_area += hole_area
                else:
                    keep.append(interior)
            filled.append(Polygon(poly.exterior, keep))
        if pruned_output_holes:
            candidate = _robust_union(filled)

        masked_area = 0.0
        if barrier_geometry is not None and not barrier_geometry.is_empty:
            # A mismatch here would break the burned-area monotonicity claim.
            if previous_geometry is not None and not previous_geometry.is_empty:
                prior_inside = previous_geometry.intersection(barrier_geometry).area
                if prior_inside > max(1e-8, previous_geometry.area * 1e-10):
                    raise MarkerTopologyError(
                        "Previously burned geometry intersects a prescribed "
                        "non-burnable barrier. Correct the accepted state first."
                    )
            masked_area = float(candidate.intersection(barrier_geometry).area)
            candidate = _robust_difference(candidate, barrier_geometry)

        if candidate.is_empty or not candidate.is_valid:
            raise MarkerTopologyError("Reconstructed burned geometry is empty or invalid")
        parts = sorted(_polygon_parts(candidate),
                       key=lambda p: (-p.area, p.centroid.x, p.centroid.y))
        if not parts:
            raise MarkerTopologyError("Burned result has no polygonal area")

        boundaries: list[TopologyBoundary] = []
        fixed_barrier_holes = 0
        for part_id, part in enumerate(parts):
            # Overlay noise leaves micrometre segments that fold into cut
            # edges after the next advection; drop them, keep real corners.
            part = shapely.simplify(part, 1e-3 * float(spacing),
                                    preserve_topology=True)
            part = orient(part, sign=1.0)
            x, y = _densify_boundary(part.exterior, spacing, n_vertices,
                                     max_vertices)
            if signed_area(x, y) <= 0:
                raise MarkerTopologyError("Exterior ring orientation error")
            boundaries.append(TopologyBoundary(x, y, "exterior", part_id))
            for interior in part.interiors:
                hole_poly = Polygon(interior)
                role: Literal["hole", "fixed_barrier"] = "hole"
                active = True
                if barrier_geometry is not None and hole_poly.area > 0:
                    ratio = hole_poly.intersection(barrier_geometry).area / hole_poly.area
                    if ratio > 1.0 - 1e-8:
                        role, active = "fixed_barrier", False
                        fixed_barrier_holes += 1
                    elif ratio > 1e-8:
                        raise MarkerTopologyError(
                            "Interior hole contains mixed burnable and non-fuel "
                            "land; classify/resolve this boundary before advancing."
                        )
                hx, hy = _densify_boundary(interior, spacing, n_vertices,
                                           max_vertices)
                if signed_area(hx, hy) >= 0:
                    raise MarkerTopologyError("Interior ring orientation error")
                boundaries.append(TopologyBoundary(hx, hy, role, part_id,
                                                   active=active))

        actual_holes = sum(len(p.interiors) for p in parts)
        expected_active_count = len(parts) + actual_holes - fixed_barrier_holes
        geometry_changed = (
            n_self_cross > 0 or n_pair_cross > 0 or
            expected_active_count != len(clean) or
            lost_area > max(1e-8, candidate.area * 1e-10,
                            OVERLAY_GRID_M * candidate.length) or
            masked_area > 1e-8 or
            pruned_input_holes > 0 or pruned_output_holes > 0
        )

        # If there was no topology event and no clipping, leave original
        # markers untouched. This prevents unnecessary numerical remeshing.
        # Only the public structured boundaries are resampled; the compatibility
        # wrapper below can pass the original markers back to spread.py.
        return TopologyResult(
            burned_geometry=candidate,
            boundaries=boundaries,
            info={
                "time_min": time_min,
                "input_rings": len(clean),
                "self_intersecting_rings": int(n_self_cross),
                "invalid_rings": int(n_invalid),  # previous spread.py API
                "pair_crossings": bool(n_pair_cross),
                "pair_crossing_count": int(n_pair_cross),
                "planar_faces": len(faces),
                "burned_faces": len(selected),
                "negative_winding_faces": rejected_negative,
                "fronts_after": len(parts),
                "holes_after": actual_holes,
                "fixed_barrier_holes": fixed_barrier_holes,
                "recovered_burned_area_m2": float(lost_area),
                "swept_added_area_m2": float(swept_added_area),
                "pruned_holes": int(pruned_input_holes + pruned_output_holes),
                "pruned_hole_area_m2": float(pruned_hole_area),
                "masked_nonfuel_area_m2": float(masked_area),
                "topology_changed": bool(geometry_changed),
            },
        )
    except MarkerTopologyError as exc:
        path = _save_diagnostic(clean, debug_dir, str(exc),
                                time_min=time_min, linework=noded,
                                previous_geometry=previous_geometry,
                                extra_geometries={"swept": swept_geometry,
                                                  "barrier": barrier_geometry})
        raise MarkerTopologyError(f"{exc} [diagnostics: {path}]") from exc


def _outer_hull_from_oriented_linework(
    rings: Sequence[Ring],
    spacing: float,
    n_vertices: int,
    *,
    previous_geometry=None,
    swept_geometry=None,
    barrier_geometry=None,
    time_min: float | None = None,
    debug_dir: str = "marker_topology_debug",
):
    """Compatibility entry point matching the revised ignacio/spread.py.

    Returns (moving_rings, full_burned_geometry, diagnostic_information).
    """
    result = reconstruct_front_topology(
        rings, spacing, n_vertices,
        previous_geometry=previous_geometry,
        swept_geometry=swept_geometry,
        barrier_geometry=barrier_geometry,
        time_min=time_min,
        debug_dir=debug_dir,
    )
    if result.info["topology_changed"]:
        moving_rings = result.active_rings
    else:
        moving_rings = [_clean_ring(r) for r in rings]
    return moving_rings, result.burned_geometry, result.info


__all__ = [
    "MarkerTopologyError", "TopologyBoundary", "TopologyResult",
    "signed_area", "winding_number", "reconstruct_front_topology",
    "_outer_hull_from_oriented_linework",
]
