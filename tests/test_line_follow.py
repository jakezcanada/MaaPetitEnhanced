"""Vertical-line following: geometry, follower decisions and closed-loop patrol runs."""
from __future__ import annotations

import math
import unittest

from maapetit.agent.action.inland_lake_fishing import _ContinuousLinePatrol
from maapetit.agent.navigation.line_contour import (
    CORNER_COMMIT_PX,
    CORNER_LEAD_PX,
    REALIGN_DEG,
    SIDESTEP_PX_PER_S,
    VerticalLineFollower,
    WhiteLineGeometry,
    analyze_white_line_geometry,
    plan_white_line_contour_2d,
)

from .test_tree_chopping import _VirtualTileWorld


def _straight(n: int = 14) -> dict[tuple[int, int], str]:
    return {(0, y): "path" for y in range(1, -n, -1)}


def _l_route(leg1: int = 8, leg2: int = 6) -> dict[tuple[int, int], str]:
    return {
        **{(0, y): "path" for y in range(1, -leg1, -1)},
        **{(x, -leg1 + 1): "path" for x in range(1, leg2)},
    }


def _world(cells, *, start=(0.0, 0.0), yaw=0.0) -> _VirtualTileWorld:
    return _VirtualTileWorld(cells, start_xy=start, enable_camera_yaw=True, camera_yaw_deg=yaw, route_style="line")


class LineGeometryTests(unittest.TestCase):
    def test_straight_line_reads_square_and_centred(self) -> None:
        geom = analyze_white_line_geometry(plan_white_line_contour_2d(_world(_straight()).capture()))
        assert geom is not None
        self.assertLess(abs(geom.heading_deg), 1.5)
        self.assertLess(abs(geom.lateral_px), 5.0)
        self.assertIsNone(geom.corner_px)

    def test_offset_and_tilt_have_the_right_signs(self) -> None:
        # Feet 0.3 tile left of the line, camera turned 6 deg left: the line is to the right and leans right.
        geom = analyze_white_line_geometry(plan_white_line_contour_2d(_world(_straight(), start=(-0.3, 0.0), yaw=-6.0).capture()))
        assert geom is not None
        self.assertGreater(geom.lateral_px, 15.0)
        self.assertGreater(geom.heading_deg, 3.0)

    def test_bend_ahead_gives_vertex_distance_and_turn(self) -> None:
        # Bend vertex 3.5 tiles (~350 ground px) ahead, turning right.
        plan = plan_white_line_contour_2d(_world(_l_route(), start=(0.0, -3.5)).capture())
        geom = analyze_white_line_geometry(plan)
        assert geom is not None and geom.corner_px is not None and geom.turn_deg is not None
        self.assertAlmostEqual(geom.corner_px, 350.0, delta=20.0)
        self.assertAlmostEqual(geom.turn_deg, 90.0, delta=6.0)
        self.assertGreater(geom.next_leg_px, 200.0)

    def test_bend_hidden_behind_character_reads_as_a_crossing_line(self) -> None:
        # Vertex ~2.2 tiles ahead: only a stub of the current leg shows above the character.
        geom = analyze_white_line_geometry(plan_white_line_contour_2d(_world(_l_route(), start=(0.0, -4.8)).capture()))
        assert geom is not None
        self.assertAlmostEqual(geom.heading_deg, 90.0, delta=8.0)
        crossing_at = -geom.lateral_px / math.sin(math.radians(geom.heading_deg))
        self.assertAlmostEqual(crossing_at, 220.0, delta=25.0)


class VerticalLineFollowerTests(unittest.TestCase):
    def _decide(self, f: VerticalLineFollower, geom: WhiteLineGeometry | None, t: float = 0.0):
        return f.decide(geom, road_half_px=45.0, walk_clock=t, sprinting=False)

    def test_rotates_until_vertical_then_runs_without_camera_input(self) -> None:
        f = VerticalLineFollower()
        dec = self._decide(f, WhiteLineGeometry(4.0, 0.0, 500.0))
        self.assertEqual((dec.action, dec.yaw_deg), ("rotate", 4.0))
        self.assertEqual(self._decide(f, WhiteLineGeometry(0.3, 0.0, 500.0)).action, "run")
        # Once running, small tilts up to REALIGN_DEG and drift inside the road are left alone.
        for i, (head, lat) in enumerate([(1.0, 8.0), (-1.2, 18.0), (1.4, -25.0)]):
            dec = self._decide(f, WhiteLineGeometry(head, lat, 500.0), 0.12 * (i + 1))
            self.assertEqual((dec.action, dec.yaw_deg, dec.strafe_key), ("run", 0.0, None))
        # A real tilt: stop and rotate by it.
        dec = self._decide(f, WhiteLineGeometry(-REALIGN_DEG - 2.0, 0.0, 500.0), 1.0)
        self.assertEqual(dec.action, "rotate")
        self.assertAlmostEqual(dec.yaw_deg, -REALIGN_DEG - 2.0)

    def test_off_the_road_sidesteps_instead_of_turning(self) -> None:
        f = VerticalLineFollower()
        self._decide(f, WhiteLineGeometry(0.0, 0.0, 500.0))
        dec = self._decide(f, WhiteLineGeometry(0.5, 45.0, 500.0), 0.12)
        self.assertEqual((dec.action, dec.yaw_deg, dec.strafe_key), ("run", 0.0, "right"))
        self.assertAlmostEqual(dec.strafe_s, 45.0 / SIDESTEP_PX_PER_S)
        self.assertEqual(self._decide(f, WhiteLineGeometry(0.5, -50.0, 500.0), 0.24).strafe_key, "left")

    def test_bend_commits_to_walk_then_turn(self) -> None:
        f = VerticalLineFollower()
        # Running straight toward a left bend: the vertex closes in 340 px/s (faster than the default guess).
        for k, dist in enumerate((500.0, 466.0, 432.0, 398.0, 364.0, 330.0)):
            far = WhiteLineGeometry(0.0, 3.0, dist, corner_px=dist, turn_deg=-90.0, next_leg_px=400.0)
            self.assertEqual(self._decide(f, far, 0.1 * k).action, "run")
        self.assertGreater(f.walk_speed(False), 300.0)
        near = WhiteLineGeometry(0.0, 3.0, 296.0, corner_px=296.0, turn_deg=-90.0, next_leg_px=400.0)
        dec = self._decide(f, near, 0.6)
        self.assertEqual(dec.action, "corner")
        self.assertAlmostEqual(dec.yaw_deg, -90.0)
        self.assertAlmostEqual(dec.walk_s, (296.0 - CORNER_LEAD_PX) / f.walk_speed(False))

    def test_staircase_and_lines_running_back_use_legacy(self) -> None:
        f = VerticalLineFollower()
        stair = WhiteLineGeometry(0.0, 0.0, 90.0, corner_px=90.0, turn_deg=90.0, next_leg_px=95.0)
        self.assertEqual(self._decide(f, stair).action, "legacy")
        self.assertEqual(self._decide(f, WhiteLineGeometry(150.0, -40.0, 60.0)).action, "legacy")
        self.assertEqual(self._decide(f, None).action, "legacy")

    def test_crossing_line_is_approached_straight_then_joined(self) -> None:
        f = VerticalLineFollower()
        dec = self._decide(f, WhiteLineGeometry(90.0, -500.0, 400.0))
        self.assertEqual((dec.action, dec.yaw_deg), ("run", 0.0))
        self.assertAlmostEqual(dec.bend_px or 0.0, 500.0, delta=1.0)
        dec = self._decide(f, WhiteLineGeometry(-88.0, 200.0, 400.0), 1.0)
        self.assertEqual(dec.action, "corner")
        self.assertAlmostEqual(dec.yaw_deg, -88.0)
        self.assertLessEqual(200.0, CORNER_COMMIT_PX)


class _LaggedCamera:
    """Camera drags land `lag_ticks` patrol ticks late, like the live game's eased camera."""

    def __init__(self, world: _VirtualTileWorld, lag_ticks: int) -> None:
        self.world = world
        self.lag_ticks = lag_ticks
        self.pending: list[tuple[int, float]] = []
        self.moves: list[int] = []
        self.tick = 0

    def __call__(self, _ctrl, dx: int, dy: int = 0, **_kw) -> bool:
        del dy
        if dx:
            self.moves.append(int(dx))
            self.pending.append((self.tick + self.lag_ticks, float(dx) / 17.2))
        return True

    def advance(self) -> None:
        self.tick += 1
        due = [d for t, d in self.pending if t <= self.tick]
        self.pending = [(t, d) for t, d in self.pending if t > self.tick]
        self.world.camera_yaw_deg += sum(due)


def _drive(world: _VirtualTileWorld, *, line_follow: bool, lag_ticks: int = 0, ticks: int = 160):
    cam = _LaggedCamera(world, lag_ticks)
    patrol = _ContinuousLinePatrol(camera_move_fn=cam, line_follow=line_follow)
    path: list[tuple[str, float, float, float]] = []
    for i in range(ticks):
        cam.advance()
        frame = world.capture()
        plan = plan_white_line_contour_2d(frame, preferred_side_sign=patrol.pivot_lock_sign)
        status, _ = patrol.step(
            world,
            world,
            frame,
            plan,
            now=0.12 * i,
            align_camera=True,
            loop_at_end=False,
            has_fish_candidate=False,
            enable_sprint=False,
        )
        path.append((status, world.wx, world.wy, world.camera_yaw_deg))
        if status in ("route_end", "line_lost", "corner_needs_camera"):
            break
    patrol.close(world)
    return path, cam.moves


def _sign_flips(moves: list[int]) -> int:
    return sum(1 for a, b in zip(moves, moves[1:]) if (a > 0) != (b > 0))


class VerticalFollowPatrolTests(unittest.TestCase):
    def test_lagged_camera_straight_line_runs_straight_after_one_rejoin(self) -> None:
        world = _world(_straight(16), start=(-0.3, 0.0), yaw=-6.0)
        path, moves = _drive(world, line_follow=True, lag_ticks=1)
        self.assertEqual(path[-1][0], "route_end")
        self.assertLessEqual(len(moves), 4)
        self.assertLessEqual(_sign_flips(moves), 1)
        # Squared up by one rotation and then ran straight: still inside the road edge rule (the test road
        # is 100 px wide, so up to 50 - 14 = 36 px off the line is left alone), never wandering further.
        self.assertTrue(all(abs(x) <= 0.36 for _, x, _, _ in path))

    def test_legacy_pure_pursuit_steers_every_tick_on_the_same_line(self) -> None:
        # Documents the behaviour being replaced: continuous small yaw nudges in both directions.
        world = _world(_straight(16), start=(-0.3, 0.0), yaw=-6.0)
        _, moves = _drive(world, line_follow=False, lag_ticks=1)
        self.assertGreater(len(moves), 8)

    def test_l_bend_is_taken_at_the_vertex_without_cutting_across(self) -> None:
        world = _world(_l_route(leg1=8, leg2=7))
        path, _ = _drive(world, line_follow=True, lag_ticks=1, ticks=200)
        statuses = [s for s, *_ in path]
        self.assertEqual(statuses[-1], "route_end")
        self.assertEqual(statuses.count("cornered"), 1)
        # Leg 1 (x = 0, up to the vertex at y = -7): stays on the road column, no diagonal shortcut.
        leg1 = [(x, y) for _, x, y, _ in path if y > -6.6]
        self.assertTrue(all(abs(x) <= 0.3 for x, _ in leg1))
        # Leg 2 (y = -7, ends at x = 6): rides it on the road column until the planner calls the route end
        # (it does so ~2.5 tiles early, once the remaining line hides behind the character).
        leg2 = [(x, y) for _, x, y, _ in path if x > 0.6]
        self.assertTrue(leg2)
        self.assertTrue(all(abs(y + 7.0) <= 0.3 for _, y in leg2))
        self.assertGreater(max(x for x, _ in leg2), 3.3)


if __name__ == "__main__":
    unittest.main()
