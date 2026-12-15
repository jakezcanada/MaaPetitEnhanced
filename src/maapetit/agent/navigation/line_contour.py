"""2D white-line Pure Pursuit continuous navigator for 《星布谷地》(Petit Planet).

Replaces discrete orthogonal stop-and-go steps on routes where the white line curves,
zigzags in staircases along a shoreline, or spans long straightaways suitable for
continuous walking and automatic `Shift` sprinting:

1. Segments the 耕种土路 + 绿茵场 white ribbon (`detect_route_line`), masks HUD corners
   and the player's own sprite/outfit (`build_player_sprite_mask`), and runs a fast
   quarter-resolution geodesic BFS strictly forward along the connected white ribbon
   (blocking the rear tail behind the player's feet so it never backtracks).
2. Samples a near lookahead point (~185 px) for continuous Pure Pursuit steering and a
   far preview point (~285 px) to anticipate staircases, 90° corners, and dead ends.
3. Steers smoothly while keeping `W` held down (automatically gliding diagonally across
   staircases in a single arc), enables `Shift` sprint on verified straight stretches,
   brakes before bends/fish/dead ends, and executes a smooth closed-loop 180° turnaround
   at open route ends.

Registration-free module safe to import from actions and unit tests.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt

from maapetit.agent.daily.runtime import Runtime
from maapetit.agent.img_types import Frame
from maapetit.agent.navigation import controller as _nav_ctrl
from maapetit.agent.navigation.controller import ForegroundInput
from maapetit.agent.navigation.line_route import pitch_to_top_down
from maapetit.agent.tree_chopping_line import detect_route_line, segment_line_route
from maapetit.agent.tree_chopping_vision import (
    PLAYER_TILE_CENTER_XY,
    build_player_sprite_mask,
    camera_vanishing_point,
    set_camera_vanishing_point,
)

__all__ = ["camera_vanishing_point", "set_camera_vanishing_point"]

DEFAULT_LOOKAHEAD_PX: float = 185.0
DEFAULT_PREVIEW_PX: float = 285.0
_DOWNSCALE: int = 4
_FORESHORTENING_Y: float = 0.75
_REAR_DEAD_END_MIN_PX: int = 900
_MIN_FORWARD_REACH_PX: float = 52.0
_MAX_ATTACH_DIST_PX: float = 380.0
_PIVOT_BEARING_DEG: float = 58.0
_STEER_DEADBAND_DEG: float = 4.5
_TURNAROUND_STEP_DX: int = 180
_TURNAROUND_MIN_DX: int = 1500
_TURNAROUND_MAX_DX: int = 3800
_TURNAROUND_LOCK_BEARING_DEG: float = 24.0
_TURNAROUND_LOCK_REACH_PX: float = 135.0

# --- Line path geometry (straight-hold steering) --------------------------------------------------
_PATH_STEP_PX: float = 20.0  # Arc spacing of `LineContour2DPlan.path_xy` samples.
_PATH_MAX_PX: float = 560.0  # Arc reach sampled ahead of the seed.
_PATH_START_PX: float = 30.0  # First sample this far along the line from the seed.
_PATH_MAX_JUMP_PX: float = 3.0 * _PATH_STEP_PX  # Bigger hop between samples: another branch.
_ROAD_SCAN_MAX_PX: float = 110.0  # Farthest a road edge is searched from the line (ground px).
_ROAD_SCAN_GAP_PX: int = 4  # Non-road pixels tolerated inside the road (grass tufts, shading).
_ROAD_MIN_HALF_PX: float = 18.0
_CORNER_DEV_PX: float = 12.0  # A path sample this far off the fitted leg starts a new leg (a bend).
_LEG_MIN_PX: float = 30.0  # Leg length needed before bends are tested.
_NEXT_LEG_FIT_PX: float = 110.0  # Arc after a bend used to fit the next leg's direction.
_BEND_TRIM_PX: float = 25.0  # Samples this close to a bend are left out of the leg fit.
_LEG_TRUST_PX: float = 80.0  # A leg stub shorter than this before a bend gives no usable direction.
_REFINE_BANDS_PX: tuple[float, ...] = (18.0, 9.0)  # Pixel re-fit: band half-widths around the leg.
_REFINE_BEHIND_PX: float = 400.0  # Line pixels this far behind the feet still count for the re-fit.
_REFINE_MIN_PX: int = 150
_REFINE_MAX_PX: int = 40000
_LEG_USABLE_PX: float = 40.0  # Less visible line than this: no geometry (legacy steering takes over).


@dataclass(frozen=True)
class LineContour2DPlan:
    """Single-frame 2D geodesic Pure Pursuit plan along the white route line."""

    found: bool
    at_dead_end: bool
    bearing_deg: float = 0.0
    preview_bearing_deg: float = 0.0
    seed_xy: tuple[float, float] = (0.0, 0.0)
    target_xy: tuple[float, float] = (0.0, 0.0)
    preview_xy: tuple[float, float] = (0.0, 0.0)
    dist_to_line_px: float = 0.0
    reach_px: float = 0.0
    rear_px: int = 0
    mask_px: int = 0
    # Points along the white line ahead (screen px), from the seed outwards every `_PATH_STEP_PX` of arc.
    path_xy: tuple[tuple[float, float], ...] = ()
    # Half-width of the brown 耕种土路 road around the white line (ground-plane px), when measurable.
    road_half_px: float | None = None
    # The cleaned full-resolution white-line mask the plan was made from (HUD and character removed).
    line_mask: Frame | None = field(default=None, repr=False, compare=False)


def _mask_hud_and_player(mask: Frame) -> Frame:
    h, w = mask.shape[:2]
    clean = mask.copy()
    clean[0 : int(round(h * 115.0 / 720.0)), 0 : int(round(w * 190.0 / 1280.0))] = 0
    clean[0 : int(round(h * 110.0 / 720.0)), int(round(w * 0.58)) : w] = 0
    clean[int(round(h * 0.72)) : h, int(round(w * 0.86)) : w] = 0
    clean[int(round(h * 0.85)) : h, 0 : int(round(w * 0.17))] = 0
    clean[build_player_sprite_mask(h, w) > 0] = 0
    return clean


def _geodesic_bfs(comp_mask: npt.NDArray[np.bool_], sx: int, sy: int) -> tuple[npt.NDArray[np.float32], float]:
    sh, sw = comp_mask.shape
    dist_map = np.full((sh, sw), -1.0, dtype=np.float32)
    dist_map[sy, sx] = 0.0
    queue: deque[tuple[int, int]] = deque([(sx, sy)])
    nbrs = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, 1, 1.4142),
    )
    max_d = 0.0
    while queue:
        cx, cy = queue.popleft()
        cd = float(dist_map[cy, cx])
        if cd > max_d:
            max_d = cd
        for dx, dy, wgt in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < sw and 0 <= ny < sh and comp_mask[ny, nx]:
                nd = cd + wgt
                prev = float(dist_map[ny, nx])
                if prev < 0.0 or nd < prev:
                    dist_map[ny, nx] = nd
                    queue.append((nx, ny))
    return dist_map, max_d


def _sample_frontier_point(
    dist_map: npt.NDArray[np.float32],
    max_d_cells: float,
    arc_cells: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
) -> tuple[float, float, float]:
    px, py = player_xy
    target_cells = min(max_d_cells, max(0.0, arc_cells))
    band = (dist_map >= max(0.0, target_cells - 2.5)) & (dist_map <= target_cells + 2.5)
    if not np.any(band):
        band = dist_map >= max(0.0, max_d_cells - 1.5)

    # Disambiguate split wavefronts (e.g. T-junctions) by choosing the frontier cluster
    # closest to straight ahead instead of averaging two opposite arms into empty grass.
    band_u8 = band.astype(np.uint8) * 255
    n_lbl, lbls, _, centroids = cv2.connectedComponentsWithStats(band_u8, connectivity=8)
    best_xy: tuple[float, float] | None = None
    best_bearing = 0.0
    best_abs = 999.0
    for lbl in range(1, n_lbl):
        tx = float(centroids[lbl][0]) * scale
        ty = float(centroids[lbl][1]) * scale
        bearing = math.degrees(math.atan2(tx - px, max(1.0, (py - ty) / _FORESHORTENING_Y)))
        if abs(bearing) < best_abs:
            best_abs = abs(bearing)
            best_bearing = bearing
            best_xy = (tx, ty)

    if best_xy is None:
        return (px, max(0.0, py - 120.0), 0.0)
    return (best_xy[0], best_xy[1], best_bearing)


def _check_overshot_side_arm(
    ribbon: Frame,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
    include_feet_row: bool = False,
) -> LineContour2DPlan | None:
    """Detect a horizontal 90° bend just behind (or beside) the player's feet after a slight overshoot."""
    sh, sw = ribbon.shape[:2]
    y0 = max(0, py_s - 10) if include_feet_row else min(sh, py_s + 3)
    y1 = min(sh, py_s + 26)
    if y1 <= y0:
        return None
    left_arm = ribbon[y0:y1, max(0, px_s - 65) : max(0, px_s - 22)]
    right_arm = ribbon[y0:y1, min(sw, px_s + 22) : min(sw, px_s + 65)]
    left_px = int(np.count_nonzero(left_arm)) * (scale * scale)
    right_px = int(np.count_nonzero(right_arm)) * (scale * scale)
    if max(left_px, right_px) < 420:
        return None
    if preferred_side_sign < 0 and left_px >= 420:
        sign = -1.0
    elif preferred_side_sign > 0 and right_px >= 420:
        sign = 1.0
    else:
        sign = -1.0 if left_px >= right_px else 1.0
    px, py = player_xy
    tx = px + sign * 180.0
    return LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=sign * 92.0,
        preview_bearing_deg=sign * 92.0,
        seed_xy=(px + sign * 95.0, py + 24.0),
        target_xy=(tx, py + 12.0),
        preview_xy=(tx, py + 12.0),
        dist_to_line_px=95.0,
        reach_px=180.0,
        rear_px=rear_px,
        mask_px=mask_px,
    )


def _sample_line_path(
    dist_map: npt.NDArray[np.float32],
    max_d_cells: float,
    *,
    player_xy: tuple[float, float],
    scale: int,
    seed_xy: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """Walk the geodesic distance map outwards and return the line's centre every `_PATH_STEP_PX` of arc."""
    # The seed is the component pixel nearest the feet, i.e. on the line's edge, and the first frontier
    # band around it is lopsided too: start a little way along, where samples sit on the centreline.
    del seed_xy
    pts: list[tuple[float, float]] = []
    step_cells = _PATH_STEP_PX / float(scale)
    limit = min(float(max_d_cells), _PATH_MAX_PX / float(scale))
    arc = _PATH_START_PX / float(scale)
    while arc <= limit + 1e-6:
        tx, ty, _ = _sample_frontier_point(dist_map, max_d_cells, arc, player_xy=player_xy, scale=scale)
        if pts and math.hypot(tx - pts[-1][0], ty - pts[-1][1]) > _PATH_MAX_JUMP_PX:
            break  # The frontier jumped to another branch (this one ended): the path stops here.
        pts.append((tx, ty))
        arc += step_cells
    return tuple(pts)


def _measure_road_half_width(
    frame: Frame,
    path_xy: Sequence[tuple[float, float]],
    *,
    player_xy: tuple[float, float],
) -> float | None:
    """Median half-width of the brown road (soil + white line) across the first stretch of `path_xy`.

    Scans perpendicular to the local line direction on the ground plane (screen `y` de-foreshortened),
    so the result compares directly with `WhiteLineGeometry.lateral_px`.
    """
    if len(path_xy) < 3 or frame.ndim < 3:
        return None
    line_m, soil_m, _ = segment_line_route(frame)
    road = (line_m > 0) | (soil_m > 0)
    h, w = road.shape[:2]
    ground = [_to_ground(p, player_xy) for p in path_xy]
    halves: list[float] = []
    for i in range(1, min(len(ground) - 1, 16)):
        dx = ground[i + 1][0] - ground[i - 1][0]
        dy = ground[i + 1][1] - ground[i - 1][1]
        n = math.hypot(dx, dy)
        if n < 1e-3:
            continue
        perp = (dy / n, -dx / n)  # Ground-plane unit normal (right of travel).
        ext: list[float] = []
        for sgn in (1.0, -1.0):
            last_on = 0.0
            gap = 0
            s = 1.0
            while s <= _ROAD_SCAN_MAX_PX:
                gx = ground[i][0] + sgn * perp[0] * s
                gy = ground[i][1] + sgn * perp[1] * s
                sx, sy = _to_screen((gx, gy), player_xy)
                ix, iy = int(round(sx)), int(round(sy))
                if not (0 <= ix < w and 0 <= iy < h):
                    break
                if road[iy, ix]:
                    last_on = s
                    gap = 0
                else:
                    gap += 1
                    if gap > _ROAD_SCAN_GAP_PX:
                        break
                s += 1.0
            ext.append(last_on)
        if min(ext) >= _ROAD_MIN_HALF_PX:  # Narrower is just the white line itself.
            halves.append(0.5 * (ext[0] + ext[1]))
    if len(halves) < 2:
        return None
    return float(np.median(np.asarray(halves, dtype=np.float32)))
def _check_offtrack_reacquire(
    ribbon: Frame,
    *,
    px_s: int,
    py_s: int,
    scale: int,
    player_xy: tuple[float, float],
    rear_px: int,
    mask_px: int,
    preferred_side_sign: int = 0,
) -> LineContour2DPlan | None:
    """Recover when the player overshot a corner onto grass and the entire ribbon sits behind/off-axis.

    Distinguishes a genuine straight dead-end (narrow vertical tail directly under feet, `dmin < 62 px`,
    horizontal width `< 140 px`) from an off-track / corner overshoot (`dmin >= 62 px` or wide lateral
    bend `bw >= 180 px` within `280 px` of feet).
    """
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(ribbon, connectivity=8)
    best_cand: tuple[float, float, float, float, float, float] | None = None
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw_px = float(stats[lbl, cv2.CC_STAT_WIDTH]) * scale
        bh_px = float(stats[lbl, cv2.CC_STAT_HEIGHT]) * scale
        span_px = math.hypot(bw_px, bh_px)
        if area < 18 or span_px < 100.0:
            continue
        ys, xs = np.where(labels == lbl)
        dists = np.hypot((xs - px_s) * scale, (ys - py_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > 280.0:
            continue
        # Reject a narrow vertical rear tail or brief forward blink on-track — only reacquire when
        # genuinely off-track onto grass with a clear lateral/corner track span in view.
        if dmin < 85.0 or bw_px < 180.0:
            continue
        # Pick the arm direction extending further sideways from the nearest point so the camera turns
        # cleanly toward the continuing corner leg rather than oscillating.
        sx_px = float(xs[idx]) * scale
        sy_px = float(ys[idx]) * scale
        left_count = int(np.count_nonzero(xs < px_s - 4))
        right_count = int(np.count_nonzero(xs > px_s + 4))
        if preferred_side_sign < 0 and left_count >= 6:
            sign = -1.0
        elif preferred_side_sign > 0 and right_count >= 6:
            sign = 1.0
        elif abs(right_count - left_count) >= 4:
            sign = 1.0 if right_count > left_count else -1.0
        else:
            sign = 1.0 if sx_px >= player_xy[0] else -1.0
        if best_cand is None or dmin < best_cand[0]:
            best_cand = (dmin, sx_px, sy_px, sign, span_px, bw_px)

    if best_cand is None:
        return None
    dmin, sx_px, sy_px, sign, span_px, _ = best_cand
    px, py = player_xy
    # Pivot strongly toward the continuing track arm so subsequent frames re-center the line ahead.
    bearing = sign * 95.0
    tx = px + sign * 180.0
    return LineContour2DPlan(
        found=True,
        at_dead_end=False,
        bearing_deg=bearing,
        preview_bearing_deg=bearing,
        seed_xy=(sx_px, sy_px),
        target_xy=(tx, sy_px),
        preview_xy=(tx, sy_px),
        dist_to_line_px=dmin,
        reach_px=min(span_px, 200.0),
        rear_px=rear_px,
        mask_px=mask_px,
    )


def plan_white_line_contour_2d(
    frame: Frame,
    *,
    lookahead_px: float = DEFAULT_LOOKAHEAD_PX,
    preview_px: float = DEFAULT_PREVIEW_PX,
    player_xy: tuple[float, float] | None = None,
    line_mask: Frame | None = None,
    seg_white_line_mask: Frame | None = None,
    preferred_side_sign: int = 0,
) -> LineContour2DPlan:
    """Compute a 2D Pure Pursuit steering plan from the white-line ribbon in `frame`."""
    if frame.ndim < 2 or frame.size == 0:
        return LineContour2DPlan(found=False, at_dead_end=False)
    h, w = frame.shape[:2]
    px, py = (
        (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1]))
        if player_xy is None
        else (float(player_xy[0]), float(player_xy[1]))
    )

    if line_mask is not None:
        raw_mask = line_mask
    elif seg_white_line_mask is not None and seg_white_line_mask.shape[:2] == (h, w):
        raw_mask = seg_white_line_mask
    else:
        raw_mask = detect_route_line(frame)
    clean = _mask_hud_and_player(raw_mask)
    mask_px = int(np.count_nonzero(clean))
    if mask_px < 120:
        return LineContour2DPlan(found=False, at_dead_end=False, mask_px=mask_px)

    scale = _DOWNSCALE
    sh, sw = max(1, h // scale), max(1, w // scale)
    small = (cv2.resize(clean, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ribbon = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k5)

    px_s = int(round(px / scale))
    py_s = int(round(py / scale))
    rear_y = min(sh, py_s + 6)  # ~24 px behind player feet

    rear_strip = ribbon[min(sh, py_s + 4) : min(sh, py_s + 60), max(0, px_s - 50) : min(sw, px_s + 50)]
    rear_px = int(np.count_nonzero(rear_strip)) * (scale * scale)

    fwd = ribbon.copy()
    fwd[rear_y:, :] = 0
    # Clear tiny disconnected under-shoe stub right beneath feet so we always lock the true forward ribbon.
    fwd[max(0, py_s - 2) : rear_y, max(0, px_s - 12) : min(sw, px_s + 12)] = 0
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fwd, connectivity=8)

    best_comp: int | None = None
    best_score = 1e9
    best_seed: tuple[int, int] | None = None
    best_seed_dist = 1e9
    anchor_y_s = py_s - 6
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        span = math.hypot(bw, bh) * scale
        if area < 8 or span < 44.0:
            continue
        ys, xs = np.where(labels == lbl)
        dists = np.hypot((xs - px_s) * scale, (ys - anchor_y_s) * scale)
        idx = int(np.argmin(dists))
        dmin = float(dists[idx])
        if dmin > _MAX_ATTACH_DIST_PX:
            continue
        score = dmin + (120.0 if span < 100.0 else 0.0)
        if preferred_side_sign != 0:
            seed_dx = (float(xs[idx]) - px_s) * scale
            comp_dx = (float(np.mean(xs)) - px_s) * scale
            if seed_dx * preferred_side_sign < -18.0 and comp_dx * preferred_side_sign < -35.0:
                score += 95.0
        if score < best_score:
            best_score = score
            best_comp = lbl
            best_seed = (int(xs[idx]), int(ys[idx]))
            best_seed_dist = dmin

    if best_comp is None or best_seed is None:
        overshot = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if overshot is not None:
            return overshot
        reacquire = _check_offtrack_reacquire(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
        )
        if reacquire is not None:
            return reacquire
        return LineContour2DPlan(
            found=False,
            at_dead_end=(rear_px >= _REAR_DEAD_END_MIN_PX),
            rear_px=rear_px,
            mask_px=mask_px,
        )

    comp_mask = labels == best_comp
    sx, sy = best_seed
    dist_map, max_d_cells = _geodesic_bfs(comp_mask, sx, sy)
    raw_reach_px = max_d_cells * scale
    seed_x = float(sx * scale)
    seed_y = float(sy * scale)

    # Discount vertical torso-occlusion gap when the line runs straight through the player.
    torso_inline = seed_y <= py - 40.0 and abs(seed_x - px) <= 95.0
    if torso_inline:
        dist_to_line = abs(seed_x - px)
        gap_credit = min(best_seed_dist, 140.0)
    else:
        dist_to_line = math.hypot(seed_x - px, max(0.0, seed_y - (py - 80.0)))
        gap_credit = min(best_seed_dist, 90.0)

    # Total forward reach from the player's feet (counting the player-body occluded straight span).
    reach_px = raw_reach_px + (gap_credit if raw_reach_px >= 40.0 else 0.0)

    near_cells = max(28.0, float(lookahead_px) - gap_credit) / scale
    far_cells = max(48.0, float(preview_px) - gap_credit) / scale
    tx, ty, b_near = _sample_frontier_point(dist_map, max_d_cells, near_cells, player_xy=(px, py), scale=scale)
    ptx, pty, b_far = _sample_frontier_point(dist_map, max_d_cells, far_cells, player_xy=(px, py), scale=scale)

    path_xy = _sample_line_path(dist_map, max_d_cells, player_xy=(px, py), scale=scale, seed_xy=(seed_x, seed_y))
    road_half_px = (
        _measure_road_half_width(frame, path_xy, player_xy=(px, py)) if line_mask is None else None
    )

    at_dead_end = raw_reach_px < _MIN_FORWARD_REACH_PX and rear_px >= _REAR_DEAD_END_MIN_PX
    if at_dead_end:
        # Even when a tiny (<52 px) corner stub remains ahead of the feet (e.g. after returning from
        # shore-approach fishing right at a 90° bend), check for a continuing lateral side arm before
        # declaring a dead-end and triggering a false 180° turnaround.
        side_arm = _check_overshot_side_arm(
            ribbon,
            px_s=px_s,
            py_s=py_s,
            scale=scale,
            player_xy=(px, py),
            rear_px=rear_px,
            mask_px=mask_px,
            preferred_side_sign=preferred_side_sign,
            include_feet_row=True,
        )
        if side_arm is not None:
            return side_arm
    return LineContour2DPlan(
        found=True,
        at_dead_end=at_dead_end,
        bearing_deg=b_near,
        preview_bearing_deg=b_far,
        seed_xy=(seed_x, seed_y),
        target_xy=(tx, ty),
        preview_xy=(ptx, pty),
        dist_to_line_px=dist_to_line,
        reach_px=reach_px,
        rear_px=rear_px,
        mask_px=mask_px,
        path_xy=path_xy,
        line_mask=clean,
        road_half_px=road_half_px,
    )


def white_line_steer_step(bearing_deg: float, last_bearing_deg: float) -> tuple[bool, int]:
    """Pure Pursuit yaw steering law for white-line patrol: returns `(need_pivot, dx)`."""
    b = float(bearing_deg)
    prev = float(last_bearing_deg)
    if abs(b) > _PIVOT_BEARING_DEG:
        dx = int(max(-260, min(260, round(b * 4.5))))
        return (True, dx)
    if abs(b) <= _STEER_DEADBAND_DEG:
        return (False, 0)
    if prev * b < 0.0 and abs(prev) < 35.0:
        gain, cap = 2.0, 150
    elif abs(b) >= 16.0 and prev * b > 0.0:
        gain, cap = 3.5, 195
    else:
        gain, cap = 2.5, 150
    dx = int(max(-cap, min(cap, round(b * gain))))
    return (False, dx if abs(dx) >= 12 else 0)


def _ground_arrays(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], player_xy: tuple[float, float]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Screen px -> ground plane around the player's feet: `x` right, `y` forward (ground px).

    With a vanishing point `(vx, vy)` the mapping is the camera's ground homography: depth goes as
    `1 / (y - vy)` and lateral offset as `(x - vx) / (y - vy)`, scaled so that at the feet it matches
    the screen (`x` 1:1, `y` stretched by `1 / _FORESHORTENING_Y`). Lines straight ahead (through the
    vanishing point) come out as `x = const`, wherever they are across the screen.
    """
    px, py = float(player_xy[0]), float(player_xy[1])
    vp = camera_vanishing_point()
    if vp is None:
        return (x - px, (py - y) / _FORESHORTENING_Y)
    vx, vy = vp
    s = (py - vy) / np.maximum(y - vy, 1.0)
    return ((x - vx) * s - (px - vx), (py - vy) / _FORESHORTENING_Y * (s - 1.0))


def _to_ground(pt: tuple[float, float], player_xy: tuple[float, float]) -> tuple[float, float]:
    gx, gy = _ground_arrays(np.asarray([float(pt[0])]), np.asarray([float(pt[1])]), player_xy)
    return (float(gx[0]), float(gy[0]))


def _to_screen(g: tuple[float, float], player_xy: tuple[float, float]) -> tuple[float, float]:
    px, py = float(player_xy[0]), float(player_xy[1])
    vp = camera_vanishing_point()
    if vp is None:
        return (px + g[0], py - g[1] * _FORESHORTENING_Y)
    vx, vy = vp
    s = 1.0 + g[1] * _FORESHORTENING_Y / (py - vy)
    s = max(s, 1e-3)
    return (vx + (g[0] + px - vx) / s, vy + (py - vy) / s)


def _fit_direction(pts: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Principal direction (unit, oriented first -> last point) and centroid of `pts`."""
    arr = np.asarray(pts, dtype=np.float64)
    c = arr.mean(axis=0)
    if len(arr) >= 3:
        _, _, vt = np.linalg.svd(arr - c, full_matrices=False)
        d = vt[0]
    else:
        d = arr[-1] - arr[0]
    n = float(np.hypot(d[0], d[1]))
    if n < 1e-9:
        return ((0.0, 1.0), (float(c[0]), float(c[1])))
    d = d / n
    if float(np.dot(arr[-1] - arr[0], d)) < 0.0:
        d = -d
    return ((float(d[0]), float(d[1])), (float(c[0]), float(c[1])))


def _cross(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _grow_leg(
    pts: Sequence[tuple[float, float]], start: int, dev_px: float
) -> tuple[list[tuple[float, float]], int | None]:
    """Collect points from `start` while they stay on one straight leg; returns `(leg, break_index)`."""
    leg = [pts[start]]
    j = start + 1
    while j < len(pts):
        p = pts[j]
        if len(leg) >= 2 and math.hypot(leg[-1][0] - leg[0][0], leg[-1][1] - leg[0][1]) >= _LEG_MIN_PX:
            d, c = _fit_direction(leg)
            if abs(_cross(d, (p[0] - c[0], p[1] - c[1]))) > dev_px:
                # One stray sample (frontier noise) is not a bend: the next one must be off the leg too.
                nxt = pts[j + 1] if j + 1 < len(pts) else None
                if nxt is not None and abs(_cross(d, (nxt[0] - c[0], nxt[1] - c[1]))) <= dev_px:
                    leg.append(p)
                    j += 1
                    continue
                return (leg, j)
        leg.append(p)
        j += 1
    return (leg, None)


@dataclass(frozen=True)
class WhiteLineGeometry:
    """The white line ahead as straight legs, in ground-plane px around the player's feet."""

    heading_deg: float  # Direction of the leg under/ahead of the player vs camera forward (+ = right).
    lateral_px: float  # Signed distance from the feet to that leg (+ = the line is to the right).
    leg_end_px: float  # How far ahead (along the leg) it stays straight / visible.
    corner_px: float | None = None  # Distance ahead to the next bend's vertex, if one is visible.
    turn_deg: float | None = None  # Signed bend angle at that vertex (+ = turn right).
    next_leg_px: float = 0.0  # Visible length of the leg after the bend.


def analyze_white_line_geometry(
    plan: LineContour2DPlan,
    *,
    player_xy: tuple[float, float] | None = None,
    corner_dev_px: float = _CORNER_DEV_PX,
) -> WhiteLineGeometry | None:
    """Fit the plan's path into the current straight leg and (optionally) the next leg after a bend."""
    if not plan.found or len(plan.path_xy) < 3:
        return None
    pxy = (float(PLAYER_TILE_CENTER_XY[0]), float(PLAYER_TILE_CENTER_XY[1])) if player_xy is None else player_xy
    ground_px: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
    if plan.line_mask is not None:
        ys, xs = np.nonzero(plan.line_mask)
        if len(xs) > _REFINE_MAX_PX:
            stride = len(xs) // _REFINE_MAX_PX + 1
            ys, xs = ys[::stride], xs[::stride]
        ground_px = _ground_arrays(xs.astype(np.float64), ys.astype(np.float64), pxy)
    return _analyze_ground_path(
        [_to_ground(p, pxy) for p in plan.path_xy], corner_dev_px, allow_skip=True, ground_px=ground_px
    )


def _refine_leg(
    ground_px: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    d: tuple[float, float],
    c: tuple[float, float],
    t_max: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Re-fit a leg on every white-line pixel along it, ahead of and behind the character.

    The coarse path samples only cover the line above the character's head; the line under and behind
    the feet is just as straight and doubles the baseline, so the angle comes out to a fraction of a
    degree. Two passes: a wide band around the coarse fit, then a tight one around the first re-fit.
    """
    gx, gy = ground_px
    for band in _REFINE_BANDS_PX:
        rx, ry = gx - c[0], gy - c[1]
        perp = rx * d[1] - ry * d[0]
        along = gx * d[0] + gy * d[1]
        sel = (np.abs(perp) <= band) & (along <= t_max) & (along >= -_REFINE_BEHIND_PX)
        if int(np.count_nonzero(sel)) < _REFINE_MIN_PX:
            break
        pts = np.stack([gx[sel], gy[sel]], axis=1)
        cen = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - cen, full_matrices=False)
        nd = vt[0]
        if float(nd[0] * d[0] + nd[1] * d[1]) < 0.0:
            nd = -nd
        d, c = (float(nd[0]), float(nd[1])), (float(cen[0]), float(cen[1]))
    return d, c


def _analyze_ground_path(
    pts: Sequence[tuple[float, float]],
    corner_dev_px: float,
    *,
    allow_skip: bool,
    ground_px: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
) -> WhiteLineGeometry | None:
    if len(pts) < 2:
        return None
    leg, brk = _grow_leg(pts, 0, corner_dev_px)
    span = math.hypot(leg[-1][0] - leg[0][0], leg[-1][1] - leg[0][1])
    if brk is not None and span < _LEG_TRUST_PX and allow_skip:
        # Only a stub of the current leg peeks out above the character before the bend: its direction
        # is noise. Describe the line by the leg after the bend (it crosses the path ahead).
        return _analyze_ground_path(pts[brk:], corner_dev_px, allow_skip=False, ground_px=ground_px)
    if span < _LEG_USABLE_PX:
        return None
    fit_leg = leg
    if brk is not None:
        # Frontier samples round a bend off early: fit the leg on samples clear of the bend.
        core = [p for p in leg if math.hypot(p[0] - leg[-1][0], p[1] - leg[-1][1]) >= _BEND_TRIM_PX]
        if len(core) >= 2:
            fit_leg = core
    d, c = _fit_direction(fit_leg)
    if ground_px is not None:
        t_end = leg[-1][0] * d[0] + leg[-1][1] * d[1]
        d, c = _refine_leg(ground_px, d, c, t_end - (_BEND_TRIM_PX if brk is not None else 0.0))
    heading = math.degrees(math.atan2(d[0], d[1]))
    lateral = _cross(c, d)  # > 0 when the line lies right of the feet.
    leg_end = leg[-1][0] * d[0] + leg[-1][1] * d[1]
    if brk is None:
        return WhiteLineGeometry(heading_deg=heading, lateral_px=lateral, leg_end_px=leg_end)

    rest = pts[brk:]
    fit_pts = [p for p in rest if math.hypot(p[0] - leg[-1][0], p[1] - leg[-1][1]) <= _NEXT_LEG_FIT_PX] or rest[:1]
    if len(fit_pts) >= 2:
        d2, c2 = _fit_direction(fit_pts)
    else:
        v = (fit_pts[0][0] - leg[-1][0], fit_pts[0][1] - leg[-1][1])
        n = math.hypot(v[0], v[1]) or 1.0
        d2, c2 = (v[0] / n, v[1] / n), fit_pts[0]
    denom = _cross(d, d2)
    if abs(denom) >= 0.2:
        t = _cross((c2[0] - c[0], c2[1] - c[1]), d2) / denom
        vertex = (c[0] + d[0] * t, c[1] + d[1] * t)
    else:
        vertex = leg[-1]
    turn = math.degrees(math.atan2(-denom, d[0] * d2[0] + d[1] * d2[1]))
    next_leg, _ = _grow_leg(rest, 0, corner_dev_px)
    next_len = max(
        math.hypot(p[0] - vertex[0], p[1] - vertex[1]) for p in next_leg
    )
    return WhiteLineGeometry(
        heading_deg=heading,
        lateral_px=lateral,
        leg_end_px=leg_end,
        corner_px=vertex[0] * d[0] + vertex[1] * d[1],
        turn_deg=turn,
        next_leg_px=next_len,
    )


# --- Vertical-line following --------------------------------------------------------------------------
# Rule: rotate the camera until the white line runs straight up the screen, then hold `W` and send no
# camera input. Bends: run on to the bend, stop on it, rotate until the next leg is vertical, go.
ALIGN_TOL_DEG: float = 0.5  # Rotating stops once the line is within this of vertical.
REALIGN_DEG: float = 1.5  # While running, a line tilted more than this triggers a stop-and-rotate.
MAX_ROTATE_STEPS: int = 4  # Rotations per straightening; after that, accept anything under REALIGN_DEG.
DEFAULT_ROAD_HALF_PX: float = 40.0  # Fallback road half-width (ground px; ~80 px road in live 1280x720 frames).
ROAD_EDGE_MARGIN_PX: float = 14.0  # Feet further than (half-width - this) from the line: sidestep back.
SIDESTEP_PX_PER_S: float = 300.0  # Ground px/s an `A`/`D` press moves the character.
SIDESTEP_MAX_S: float = 0.25
CORNER_MIN_TURN_DEG: float = 35.0  # Bends at least this sharp are walked to and turned at.
CROSSING_MAX_DEG: float = 120.0  # A line steeper than this runs back at the player (route end): legacy.
CROSSING_FLIP_DEG: float = 100.0  # Crossing lines steeper than this are joined the other way (smaller turn).
CORNER_COMMIT_PX: float = 300.0  # Commit to a bend when its vertex is this close (it hides at ~200 px).
CORNER_LEAD_PX: float = 8.0  # Stop this much before the vertex (the stop glide covers it).
CORNER_SLOWDOWN_PX: float = 460.0  # No sprint with a bend closer than this.
STAIR_NEXT_LEG_PX: float = 140.0  # A bend followed by a leg shorter than this is a staircase step.
WALK_SPEED_DEFAULT_PX_S: float = 250.0  # Ground px/s walking, until measured on the way to a bend.
SPRINT_SPEED_DEFAULT_PX_S: float = 420.0
_SPEED_MIN_PX_S: float = 120.0
_SPEED_MAX_PX_S: float = 650.0
_SPEED_EMA: float = 0.4


@dataclass(frozen=True)
class LineFollowDecision:
    """`rotate`: stop and turn the camera by `yaw_deg`. `run`: hold `W` (and `strafe_key` for `strafe_s`).
    `corner`: keep walking `walk_s`, stop, turn by `yaw_deg`. `legacy`: use the old Pure Pursuit step."""

    action: Literal["run", "rotate", "corner", "legacy"]
    yaw_deg: float = 0.0
    walk_s: float = 0.0
    strafe_key: Literal["left", "right"] | None = None
    strafe_s: float = 0.0
    bend_px: float | None = None  # Distance ahead to the next turn, if one is coming.
    reason: str = ""


class VerticalLineFollower:
    """Keeps the white line vertical on screen with as few camera moves as possible.

    - Not aligned yet (or the line has tilted past `REALIGN_DEG` while running): stop, rotate by the
      measured tilt, look again; repeat until within `ALIGN_TOL_DEG`. Turning while stopped means the
      next frame shows the finished turn, so there is nothing to overshoot.
    - Aligned: hold `W`, no camera input. The camera only ever turns again if the line really tilts.
    - Feet off the brown road (the line vertical but beside the character): a short `A`/`D` sidestep
      while walking. The camera is not touched for that.
    - A bend ahead: keep running until its vertex is `CORNER_COMMIT_PX` away, then walk the rest by
      time (the vertex disappears behind the character) using the walking speed measured on the
      approach, stop on it, and rotate by the bend angle. The next ticks rotate out any residual tilt.
    """

    def __init__(self) -> None:
        self.aligned: bool = False
        self._rotations: int = 0  # Rotate steps in the current straightening.
        self.speed_px_s: dict[bool, float] = {False: WALK_SPEED_DEFAULT_PX_S, True: SPRINT_SPEED_DEFAULT_PX_S}
        self._track: tuple[float, float, bool] | None = None  # (walk clock, bend_px, sprinting)

    def reset(self) -> None:
        self.aligned = False
        self._rotations = 0
        self._track = None

    def walk_speed(self, sprinting: bool) -> float:
        return self.speed_px_s[bool(sprinting)]

    def _learn_speed(self, bend_px: float | None, walk_clock: float, sprinting: bool) -> None:
        """Walking speed from how fast a bend's vertex approaches while running straight."""
        prev, self._track = self._track, (None if bend_px is None else (walk_clock, bend_px, sprinting))
        if prev is None or bend_px is None or prev[2] != sprinting:
            return
        dt, dd = walk_clock - prev[0], prev[1] - bend_px
        if dt >= 0.08 and dd > 0.0:
            sample = max(_SPEED_MIN_PX_S, min(_SPEED_MAX_PX_S, dd / dt))
            self.speed_px_s[sprinting] += _SPEED_EMA * (sample - self.speed_px_s[sprinting])

    def decide(
        self,
        geom: WhiteLineGeometry | None,
        *,
        road_half_px: float | None,
        walk_clock: float,
        sprinting: bool,
    ) -> LineFollowDecision:
        if geom is None:
            self.reset()
            return LineFollowDecision("legacy", reason="no_geometry")
        head, lat = float(geom.heading_deg), float(geom.lateral_px)
        if abs(head) > CROSSING_MAX_DEG:
            self.reset()  # Route end / overshoot: legacy dead-end and turnaround logic owns it.
            return LineFollowDecision("legacy", reason="runs_back")

        # Where the patrol must turn next, and by how much (relative to the camera).
        bend_px: float | None = None
        bend_yaw = 0.0
        if geom.corner_px is not None and geom.turn_deg is not None and abs(geom.turn_deg) >= CORNER_MIN_TURN_DEG:
            if geom.next_leg_px < STAIR_NEXT_LEG_PX:
                self.reset()  # Staircase zig-zag: legacy Pure Pursuit glides it diagonally.
                return LineFollowDecision("legacy", reason="staircase")
            bend_px, bend_yaw = float(geom.corner_px), head + float(geom.turn_deg)
        elif abs(head) >= CORNER_MIN_TURN_DEG:
            # The visible line runs across the walking direction (bend vertex already hidden behind the
            # character, or walking up to the route from the side): it meets the forward ray `s` ahead.
            sin_h = math.sin(math.radians(head))
            s = -lat / sin_h if abs(sin_h) > 1e-3 else -1.0
            if s >= 0.0:
                bend_px = s
                bend_yaw = head - math.copysign(180.0, head) if abs(head) > CROSSING_FLIP_DEG else head
        self._learn_speed(bend_px if self.aligned else None, walk_clock, sprinting)

        if bend_px is not None:
            if bend_px <= CORNER_COMMIT_PX:
                walk_s = max(0.0, bend_px - CORNER_LEAD_PX) / self.walk_speed(sprinting)
                self.reset()
                return LineFollowDecision("corner", yaw_deg=bend_yaw, walk_s=walk_s, bend_px=bend_px, reason="bend")
            if abs(head) >= CORNER_MIN_TURN_DEG:
                return LineFollowDecision("run", bend_px=bend_px, reason="approach")  # Straight on to it.

        tol = REALIGN_DEG if (self.aligned or self._rotations >= MAX_ROTATE_STEPS) else ALIGN_TOL_DEG
        if abs(head) > tol:
            self.aligned = False
            self._rotations += 1
            return LineFollowDecision("rotate", yaw_deg=head, bend_px=bend_px, reason="tilted")
        self.aligned = True
        self._rotations = 0

        half = float(road_half_px) if road_half_px is not None else DEFAULT_ROAD_HALF_PX
        off = abs(lat) - max(8.0, half - ROAD_EDGE_MARGIN_PX)
        if off > 0.0:
            # Back toward the line, aiming for its middle (not just the road edge).
            strafe_s = min(SIDESTEP_MAX_S, abs(lat) / SIDESTEP_PX_PER_S)
            key: Literal["left", "right"] = "right" if lat > 0.0 else "left"
            return LineFollowDecision("run", strafe_key=key, strafe_s=strafe_s, bend_px=bend_px, reason="off_road")
        return LineFollowDecision("run", bend_px=bend_px, reason="straight")


def should_white_line_sprint(
    *,
    walking: bool,
    plan: LineContour2DPlan | None,
    has_fish_candidate: bool = False,
    fish_confirm_streak: int = 0,
    turn_in_place: bool = False,
    stall_ticks: int = 0,
    currently_sprinting: bool = False,
    straight_ticks: int = 3,
) -> bool:
    """Decide whether white-line patrol should hold Shift sprint (auto-brakes on bends/fish/ends)."""
    if (
        (not walking)
        or plan is None
        or (not plan.found)
        or plan.at_dead_end
        or has_fish_candidate
        or fish_confirm_streak > 0
        or turn_in_place
        or stall_ticks > 0
    ):
        return False
    min_reach = 195.0 if currently_sprinting else 235.0
    if float(plan.reach_px) < min_reach:
        return False
    max_dist = 110.0 if currently_sprinting else 75.0
    if float(plan.dist_to_line_px) > max_dist:
        return False
    max_bearing = 15.0 if currently_sprinting else 10.0
    max_preview = 22.0 if currently_sprinting else 16.0
    if abs(float(plan.bearing_deg)) > max_bearing or abs(float(plan.preview_bearing_deg)) > max_preview:
        return False
    if (not currently_sprinting) and int(straight_ticks) < 3:
        return False
    return True


def smooth_white_line_turnaround(
    runtime: Runtime,
    adapter: ForegroundInput,
    *,
    plan_fn: Callable[[Frame], LineContour2DPlan] = plan_white_line_contour_2d,
    camera_move_fn: Callable[..., object] | None = None,
    turn_sign: int = 1,
) -> bool:
    """Smoothly rotate ~180° until the reverse white line locks straight ahead."""
    move_fn = _nav_ctrl.relative_camera if camera_move_fn is None else camera_move_fn
    sign = 1 if turn_sign >= 0 else -1
    total_dx = 0
    adapter.check()
    while total_dx < _TURNAROUND_MAX_DX and not runtime.stopped:
        step_dx = sign * _TURNAROUND_STEP_DX
        move_fn(runtime.controller, step_dx, 0)
        total_dx += abs(step_dx)
        runtime.sleep(0.055)
        if total_dx < _TURNAROUND_MIN_DX:
            continue
        frame = runtime.capture()
        if frame is None:
            continue
        plan = plan_fn(frame)
        if (
            plan.found
            and not plan.at_dead_end
            and plan.reach_px >= _TURNAROUND_LOCK_REACH_PX
            and abs(plan.bearing_deg) <= _TURNAROUND_LOCK_BEARING_DEG
        ):
            pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=move_fn)
            return True
    pitch_to_top_down(runtime, adapter, steps=2, dy_step=160, camera_move_fn=move_fn)
    return not runtime.stopped
