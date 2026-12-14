"""Shared pytest setup."""
from __future__ import annotations

import pytest

from maapetit.agent.navigation import line_contour


@pytest.fixture(autouse=True)
def _top_down_test_world():
    """The unit-test virtual worlds render a true top-down (affine) view: no perspective to undo."""
    saved = line_contour.camera_vanishing_point()
    line_contour.set_camera_vanishing_point(None)
    yield
    line_contour.set_camera_vanishing_point(saved)
