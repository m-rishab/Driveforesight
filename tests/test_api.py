import subprocess
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from driveforesight import api
from driveforesight.perception import Detection


@pytest.fixture
def service(tmp_path, monkeypatch):
    class FixtureDetector:
        def predict(self, _):
            return [Detection(np.array([0.3, 0.4, 0.6, 0.8]), "car", 0.9)]

    class FixtureModels:
        def __init__(self):
            from threading import Lock

            self.lock = Lock()
            self.detector = FixtureDetector()
            self.segmenter = self.depth = self.forecast = None

    monkeypatch.setattr(api, "RUNTIME", tmp_path)
    monkeypatch.setattr(api, "SharedModels", FixtureModels)
    with TestClient(api.app) as client:
        yield client


def test_upload_stream_exports_and_history(service, tmp_path):
    video_file = tmp_path / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=128x96:rate=15",
            "-threads",
            "1",
            "-t",
            "1",
            "-c:v",
            "mpeg4",
            str(video_file),
        ],
        check=True,
    )
    with video_file.open("rb") as handle:
        response = service.post(
            "/api/v1/videos/upload", files={"file": ("fixture.mp4", handle)}
        )
    assert response.status_code == 201
    video = response.json()
    assert video["duration"] == pytest.approx(1)
    session = service.post("/api/v1/sessions", json={"video_id": video["id"]}).json()
    key = session["id"]
    prefix = f"/api/v1/sessions/{key}"
    with service.websocket_connect(f"/ws/v1/sessions/{key}") as stream:
        assert stream.receive_json()["status"] == "created"
        assert service.post(f"{prefix}/start").status_code == 200
        assert stream.receive_json()["status"] == "running"
        frame = stream.receive_json()
        assert frame["type"] == "frame"
        assert frame["objects"][0]["id"] == 1
        assert frame["risk"] is None
        assert service.post(f"{prefix}/pause").json()["status"] == "paused"
        assert (
            service.post(f"{prefix}/seek", json={"timestamp": 0.4}).status_code == 200
        )
        while (packet := stream.receive_json())["type"] != "frame" or packet[
            "timestamp"
        ] != 0.4:
            assert packet.get("status") not in ("failed", "complete")
        assert service.post(f"{prefix}/resume").json()["status"] == "running"
        deadline = time.monotonic() + 5
        while (
            service.get(prefix).json()["status"] != "complete"
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
    assert service.get(prefix).json()["status"] == "complete"
    assert service.get(f"{prefix}/metrics").json()["processed_frames"] >= 3
    assert service.get(f"{prefix}/events").json()[0]["type"] == "track_entered"
    export = service.post(f"{prefix}/export", json={"format": "json"}).json()
    report = service.get(export["url"]).json()
    assert report["research_only"] is True
    assert all("image" not in item for item in report["frames"])
    assert service.delete(f"/api/v1/videos/{video['id']}").status_code == 200


def test_live_binary_input_and_invalid_upload(service):
    assert (
        service.post(
            "/api/v1/videos/upload", files={"file": ("file.txt", b"data")}
        ).status_code
        == 415
    )
    assert (
        service.post(
            "/api/v1/videos/upload", files={"file": ("file.mp4", b"data")}
        ).status_code
        == 422
    )
    key = service.post("/api/v1/sessions", json={"mode": "live"}).json()["id"]
    assert service.post(f"/api/v1/sessions/{key}/start").status_code == 200
    with (
        service.websocket_connect(f"/ws/v1/sessions/{key}") as stream,
        service.websocket_connect(f"/ws/v1/sessions/{key}/input") as live,
    ):
        assert stream.receive_json()["status"] == "running"
        live.send_bytes(b"invalid frame")
        assert live.receive_json()["type"] == "error"
        valid, jpg = cv2.imencode(".jpg", np.zeros((72, 96, 3), dtype=np.uint8))
        assert valid
        live.send_bytes(jpg.tobytes())
        assert live.receive_json()["type"] == "ack"
        assert stream.receive_json()["resolution"] == [96, 72]


def test_inference_failure_records_stage_and_session(service, monkeypatch, caplog):
    def broken_inference(_, __, ___):
        raise RuntimeError("fixture inference fault")

    monkeypatch.setattr(api.Scene, "process", broken_inference)
    key = service.post("/api/v1/sessions", json={"mode": "live"}).json()["id"]
    assert service.post(f"/api/v1/sessions/{key}/start").status_code == 200
    valid, jpeg = cv2.imencode(".jpg", np.zeros((24, 32, 3), dtype=np.uint8))
    assert valid
    with (
        service.websocket_connect(f"/ws/v1/sessions/{key}") as stream,
        service.websocket_connect(f"/ws/v1/sessions/{key}/input") as live,
    ):
        assert stream.receive_json()["status"] == "running"
        live.send_bytes(jpeg.tobytes())
        status = stream.receive_json()
        assert status["status"] == "failed"
        assert "Frame inference" in status["error"]
        assert key in status["error"]
    assert service.get(f"/api/v1/sessions/{key}").json()["error"] == status["error"]
    assert "fixture inference fault" in caplog.text


def test_saved_warning_keeps_original_track_and_lead_up(service):
    session = service.post("/api/v1/sessions", json={"mode": "live"}).json()
    key = session["id"]
    active = api.app.state.active[key]
    before_track = {"timestamp": 0.4, "frame_id": 2, "objects": [{"id": 4}]}
    with_track = {"timestamp": 2.0, "frame_id": 10, "objects": [{"id": 34}]}
    warning = {"type": "possible_overlap", "frame_id": 12, "track_id": 34}
    active.review_buffer.extend([before_track, with_track])
    api.save_warning(
        active, {"timestamp": 2.4, "frame_id": 12, "objects": [{"id": 34}]}, warning
    )
    response = service.get(f"/api/v1/sessions/{key}/warnings/12/34")
    assert response.status_code == 200
    assert response.json()["lead_up"] == with_track
    assert response.json()["context_start"] == before_track
    assert response.json()["warning"] == warning
    assert service.get(f"/api/v1/sessions/{key}/warnings/12/4").status_code == 404
