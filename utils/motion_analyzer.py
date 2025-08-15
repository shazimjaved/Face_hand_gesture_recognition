from __future__ import annotations
import collections
from typing import Deque, Optional, Tuple

Point = Tuple[float, float]

class MotionAnalyzer:
    """
    Tracks 2D points over time and estimates direction and speed.
    Used for face (center) and hand (index tip) movement summaries.
    """
    def __init__(self, history_size: int = 5):
        self.history_size = history_size
        self.points: Deque[Point] = collections.deque(maxlen=history_size)

    def update(self, pt: Optional[Point]) -> None:
        if pt is not None:
            self.points.append(pt)

    def get_delta(self) -> Tuple[float, float]:
        if len(self.points) < 2:
            return 0.0, 0.0
        x0, y0 = self.points[0]
        x1, y1 = self.points[-1]
        return x1 - x0, y1 - y0

    def get_direction(self, threshold: float = 0.02) -> str:
        dx, dy = self.get_delta()
        up_down = 'up' if dy < -threshold else ('down' if dy > threshold else '')
        left_right = 'left' if dx < -threshold else ('right' if dx > threshold else '')
        if up_down and left_right:
            return f"{up_down}-{left_right}"
        return up_down or left_right or 'still'

    def get_speed(self) -> float:
        dx, dy = self.get_delta()
        return (dx * dx + dy * dy) ** 0.5

    def last_point(self) -> Optional[Point]:
        return self.points[-1] if self.points else None

    def first_point(self) -> Optional[Point]:
        return self.points[0] if self.points else None


def face_yaw_from_eyes(left_eye: Point, right_eye: Point) -> float:
    lx, _ = left_eye
    rx, _ = right_eye
    return (rx - lx) - 0.3


def yaw_to_label(yaw: float, thresh: float = 0.02) -> str:
    if yaw > thresh:
        return 'looking right'
    if yaw < -thresh:
        return 'looking left'
    return 'looking center'
