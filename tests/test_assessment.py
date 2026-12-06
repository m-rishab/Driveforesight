import numpy as np

from driveforesight.assessment import assess


def track(depths, lateral=0, center_shift=0):
    return [
        (
            index / 5,
            np.array(
                [
                    (center := 0.5 + lateral / depth * 0.54 + index * center_shift)
                    - 0.07,
                    0.35,
                    center + 0.07,
                    0.35 + 1.6 / depth,
                ]
            ),
        )
        for index, depth in enumerate(depths)
    ]


def test_assessment_identifies_closing_overlap_and_estimates_gap():
    result = assess("car", track([13, 12, 11, 10, 9, 8]), 16 / 9)
    assert result["overlap"] == "possible"
    assert result["closing"] == "Closing"
    assert result["gap_m"][0] < 9 < result["gap_m"][1]


def test_assessment_reports_lateral_motion_and_separation():
    result = assess(
        "car", track([15, 14, 13, 12, 11, 10], lateral=4, center_shift=0.01), 16 / 9
    )
    assert result["overlap"] == "not_seen"
    assert result["direction"] == "Moving right in view"
    assert result["motion_vector"][0] > 0


def test_assessment_holds_back_when_vehicle_is_clipped_or_history_is_short():
    short = assess("car", track([14, 14]), 16 / 9)
    assert short["overlap"] == "unclear"
    assert short["gap_m"] is not None
    clipped = assess("car", [(0.0, np.array([0, 0.2, 0.4, 0.8]))], 16 / 9)
    assert clipped["overlap"] == "unclear"
    assert clipped["gap_m"] is None
