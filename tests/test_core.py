import numpy as np
import torch

from driveforesight.forecast import (
    MODES,
    STEPS,
    DriveForesightNet,
    objective,
    synthetic,
    train,
)
from driveforesight.perception import Detection, Tracker, ground_point, road_polygons


def test_tracker_associates_low_confidence_measurement_with_existing_track():
    tracker = Tracker()
    first = Detection(np.array([0.2, 0.4, 0.4, 0.7]), "car", 0.92)
    second = Detection(np.array([0.22, 0.4, 0.42, 0.7]), "car", 0.2)
    established = tracker.step([first], 0)[0]
    detections = tracker.step([second], 1)
    assert len(detections) == 1
    assert detections[0].id == established.id
    assert len(detections[0].history) == 2
    assert tracker.step([], 7) == []
    assert tracker.tracks == {}


def test_ground_plane_and_road_mask_are_relative():
    assert (
        ground_point(np.array([0.4, 0.4, 0.6, 0.64]))[1]
        > ground_point(np.array([0.4, 0.4, 0.6, 0.8]))[1]
    )
    mask = np.zeros((24, 24), dtype=bool)
    mask[10:21, 5:20] = True
    assert len(road_polygons(mask)) == 1


def test_masked_forecaster_has_finite_gradients():
    torch.set_num_threads(2)
    tracks, observed, frames, target, risk = synthetic(3, 4)
    observed[:, :2] = False
    model = DriveForesightNet()
    result = model(tracks, observed, frames)
    assert result[0].shape == (4, 4, MODES, STEPS, 2)
    assert result[2].shape == (4, 3)
    loss = objective(result, target, risk)
    loss.backward()
    assert all(
        parameter.grad is not None and parameter.grad.isfinite().all()
        for parameter in model.parameters()
    )
    assert not torch.equal(tracks, synthetic(4, 4)[0])


def test_smoke_training_saves_reloadable_checkpoint(tmp_path):
    result = train(tmp_path, epochs=1, count=32, accelerator="cpu")
    assert len(result["loss"]) == 1
    assert 0 <= result["auroc"] <= 1
    assert (tmp_path / "driveforesight-smoke.pt").stat().st_size > 1024


def test_detector_maps_crop_boxes_and_suppresses_cross_label_duplicates():
    from driveforesight.perception import Detector

    detector = Detector.__new__(Detector)
    zoomed = Detection(np.array([0.5, 0.4, 0.6, 0.6]), "car", 0.7)
    expected = np.array([0.24, 0.408, 0.288, 0.502])
    original = Detection(expected, "truck", 0.6)
    responses = iter([[original], [zoomed], [], []])
    detector.detect = lambda _: next(responses)
    result = detector.predict(np.zeros((400, 1000, 3), dtype=np.uint8))
    assert len(result) == 1
    assert result[0].label == "car"
    np.testing.assert_allclose(result[0].box, expected)
