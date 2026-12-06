"""Explain short-horizon camera-frame motion using a rough monocular model."""

from dataclasses import asdict, dataclass
from math import radians, tan

import numpy as np

HORIZON = 2.0
HEIGHT_RANGES = {
    "car": (1.35, 1.95),
    "bus": (2.7, 3.7),
    "truck": (2.2, 4.1),
    "motorcycle": (1.15, 1.85),
    "bicycle": (1.25, 1.9),
}
VEHICLE_HALF_WIDTHS = {
    "car": 0.95,
    "bus": 1.25,
    "truck": 1.25,
    "motorcycle": 0.45,
    "bicycle": 0.4,
}


@dataclass(frozen=True)
class MotionAssessment:
    direction: str
    closing: str
    gap_m: tuple[int, int] | None
    overlap: str
    reason: str
    motion_vector: tuple[float, float] | None = None


def assess(label, observations, aspect_ratio):
    """Estimate apparent depth and overlap under a straight, fixed-camera assumption."""
    latest, box = observations[-1]
    x1, y1, x2, y2 = box
    sample = [(t, b) for t, b in observations if latest - t <= 1.8]
    span = sample[-1][0] - sample[0][0]
    direction = "Tracking…"
    vector = None
    if len(sample) >= 4 and span >= 0.55:
        points = np.asarray([((b[0] + b[2]) / 2, b[3]) for _, b in sample])
        delta = np.median(points[-2:], axis=0) - np.median(points[:2], axis=0)
        direction = (
            "Moving left in view"
            if delta[0] < -0.022
            else "Moving right in view"
            if delta[0] > 0.022
            else "Little sideways movement"
        )
        if abs(delta[0]) > 0.022:
            vector = (
                float(np.clip(delta[0] * 1.6, -0.16, 0.16)),
                float(np.clip(delta[1], -0.10, 0.10)),
            )

    if label not in HEIGHT_RANGES:
        return asdict(
            MotionAssessment(
                direction,
                "Unknown",
                None,
                "unclear",
                "This object is outside the vehicle distance model.",
                vector,
            )
        )

    def usable(b):
        return (
            0.005 < b[0] < b[2] < 0.995
            and 0.01 < b[1] < b[3] < 0.985
            and b[3] - b[1] >= 0.045
        )

    if not usable(box):
        return asdict(
            MotionAssessment(
                direction,
                "Unknown",
                None,
                "unclear",
                "Vehicle is partly out of frame or too small to estimate a gap.",
                vector,
            )
        )

    low_height, high_height = HEIGHT_RANGES[label]
    height_midpoint = (low_height + high_height) * 0.5
    focal = 0.5 / tan(radians(55 / 2))

    def position(b):
        depth = focal * height_midpoint / (b[3] - b[1])
        horizontal_focal = focal / aspect_ratio
        return depth * ((b[0] + b[2]) * 0.5 - 0.5) / horizontal_focal, depth

    good = [(t, b) for t, b in sample if usable(b)]
    recent = good[-3:]
    # This range reflects assumed vehicle heights and lens angles, not a confidence interval.
    heights = [b[3] - b[1] for _, b in recent]
    apparent = float(np.median(heights))
    bounds = (
        max(1, int(0.5 / tan(radians(65 / 2)) * low_height / apparent)),
        max(2, int(np.ceil(0.5 / tan(radians(45 / 2)) * high_height / apparent))),
    )
    if len(good) < 4 or good[-1][0] - good[0][0] < 0.55:
        return asdict(
            MotionAssessment(
                direction,
                "Unknown",
                bounds,
                "unclear",
                "Waiting for enough clear observations to estimate closing motion.",
                vector,
            )
        )

    times = np.asarray([t - latest for t, _ in good])
    positions = np.asarray([position(b) for _, b in good])
    velocity, current = np.linalg.lstsq(
        np.column_stack((times, np.ones(len(times)))), positions, rcond=None
    )[0]
    residual = positions - (times[:, None] * velocity + current)
    if np.median(np.linalg.norm(residual, axis=1)) > max(1.4, current[1] * 0.12):
        return asdict(
            MotionAssessment(
                direction,
                "Unknown",
                bounds,
                "unclear",
                "The estimated positions jump across frames, so the projected gap is unreliable.",
                vector,
            )
        )

    closing = (
        "Closing"
        if velocity[1] < -0.9
        else "Gap opening"
        if velocity[1] > 0.9
        else "Gap roughly steady"
    )
    future = current + np.linspace(0, HORIZON, 21)[:, None] * velocity
    corridor = np.abs(future[:, 0]) < 1.1 + VEHICLE_HALF_WIDTHS[label]
    near = (future[:, 1] <= 5.0) & (future[:, 1] >= 0)
    if closing == "Closing" and np.any(corridor & near):
        reason = "The gap is closing and this vehicle projects into the straight-ahead corridor."
        overlap = "possible"
    elif closing != "Closing":
        reason = (
            "The estimated distance is steady or increasing over the visible track."
        )
        overlap = "not_seen"
    elif not corridor.any():
        reason = (
            "Its projected position stays to the side of the straight-ahead corridor."
        )
        overlap = "not_seen"
    else:
        reason = "The gap is closing, but the projected vehicle remains beyond the near-gap zone."
        overlap = "not_seen"
    return asdict(MotionAssessment(direction, closing, bounds, overlap, reason, vector))
