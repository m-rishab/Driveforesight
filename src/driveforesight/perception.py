"""Local road perception and temporally associated observations."""

import base64
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .assessment import assess
from .assets import ROOT
from .dashcam_overlap import (
    OVERLAP_CHECKPOINT,
    OVERLAP_THRESHOLD,
    load_overlap,
    score_tracks,
)
from .forecast import CONTEXT, DT, DriveForesightNet

ROAD_USERS = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
AUTOMOBILES = {"car", "bus", "truck"}
MOTOR_VEHICLES = AUTOMOBILES | {"motorcycle"}
PROFILES = {
    "lite": (640, 5, 16, 5),
    "balanced": (960, 5, 24, 3),
    "performance": (1280, 5, 32, 1),
}
CHECKPOINT = Path("artifacts/driveforesight-smoke.pt")
CITYSCAPES_COLORS = np.array(
    [
        [128, 64, 128],
        [244, 35, 232],
        [70, 70, 70],
        [102, 102, 156],
        [190, 153, 153],
        [153, 153, 153],
        [250, 170, 30],
        [220, 220, 0],
        [107, 142, 35],
        [152, 251, 152],
        [70, 130, 180],
        [220, 20, 60],
        [255, 0, 0],
        [0, 0, 142],
        [0, 0, 70],
        [0, 60, 100],
        [0, 80, 100],
        [0, 0, 230],
        [119, 11, 32],
    ],
    dtype=np.uint8,
)


def png_data(image):
    ok, encoded = cv2.imencode(".png", image)
    return base64.b64encode(encoded).decode("ascii") if ok else None


def sample_flow(field):
    height, width = field.shape[:2]
    return [
        (
            round(x / width, 4),
            round(y / height, 4),
            round(float(field[y, x, 0]) / width, 5),
            round(float(field[y, x, 1]) / height, 5),
        )
        for y in range(6, height, 10)
        for x in range(6, width, 10)
        if np.linalg.norm(field[y, x]) >= 0.4
    ]


@dataclass
class Detection:
    box: np.ndarray
    label: str
    score: float


def overlap(a, b):
    intersection = np.maximum(
        0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    ).prod()
    return intersection / max(
        1e-9, (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - intersection
    )


def ground_point(box):
    """Map an image contact point into a relative plane with an assumed horizon."""
    contact = max(0.08, float(box[3]) - 0.40)
    return np.array(
        [
            np.clip(((box[0] + box[2]) * 0.5 - 0.5) / (2 * contact), -1.0, 1.0),
            np.clip(0.10 / contact - 0.12, 0.0, 1.2),
        ],
        dtype=np.float32,
    )


class Detector:
    def __init__(self, path=ROOT / "yolox_tiny.onnx"):
        self.network = cv2.dnn.readNetFromONNX(str(path))
        cells, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[: 416 // stride, : 416 // stride]
            cells.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.extend([stride] * x.size)
        self.cells = np.concatenate(cells)
        self.strides = np.asarray(strides)[:, None]

    def predict(self, frame):
        height, width = frame.shape[:2]
        candidates = self.detect(frame)
        if width >= 320 and height >= 180:
            top, bottom = round(height * 0.22), round(height * 0.69)
            full_size = np.array([width, height] * 2)
            for start, end in ((0.0, 0.48), (0.31, 0.71), (0.55, 1.0)):
                left, right = round(width * start), round(width * end)
                crop = frame[top:bottom, left:right]
                scale = np.array([right - left, bottom - top] * 2)
                origin = np.array([left, top] * 2)
                for item in self.detect(crop):
                    if (
                        item.score >= 0.20
                        and item.label in MOTOR_VEHICLES
                        and np.all(item.box[:2] > 0.01)
                        and np.all(item.box[2:] < 0.99)
                    ):
                        mapped = (item.box * scale + origin) / full_size
                        candidates.append(Detection(mapped, item.label, item.score))
        return merge_detections(candidates)

    def detect(self, frame):
        height, width = frame.shape[:2]
        ratio = 416 / max(height, width)
        padded = np.full((416, 416, 3), 114, dtype=np.uint8)
        resized = cv2.resize(
            frame, (max(1, int(width * ratio)), max(1, int(height * ratio)))
        )
        padded[: resized.shape[0], : resized.shape[1]] = resized
        self.network.setInput(cv2.dnn.blobFromImage(padded))
        output = self.network.forward()[0]
        scores = output[:, 4] * output[:, 5:].max(axis=1)
        classes = output[:, 5:].argmax(axis=1)
        centers = (output[:, :2] + self.cells) * self.strides
        sizes = np.exp(output[:, 2:4]) * self.strides
        scale = ratio * np.asarray([width, height])
        boxes = np.column_stack(
            ((centers - sizes / 2) / scale, (centers + sizes / 2) / scale)
        )
        boxes = boxes.clip(0, 1)
        result = []
        for category, name in ROAD_USERS.items():
            candidates = np.flatnonzero((classes == category) & (scores >= 0.13))
            for idx in candidates:
                box = boxes[idx]
                if np.any(box[2:] <= box[:2]):
                    continue
                result.append(Detection(box, name, float(scores[idx])))
        return result


def merge_detections(detections):
    selected = []
    for candidate in sorted(detections, key=lambda item: item.score, reverse=True):
        for previous in selected:
            same_vehicle_family = (
                candidate.label in AUTOMOBILES and previous.label in AUTOMOBILES
            )
            threshold = 0.45 if candidate.label == previous.label else 0.60
            if (candidate.label == previous.label or same_vehicle_family) and (
                overlap(candidate.box, previous.box) > threshold
            ):
                break
        else:
            selected.append(candidate)
    return selected


@dataclass
class Track:
    id: int
    detection: Detection
    seen: int
    history: deque = field(default_factory=lambda: deque(maxlen=CONTEXT))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    observations: deque = field(default_factory=lambda: deque(maxlen=CONTEXT))
    trajectory: deque = field(default_factory=lambda: deque(maxlen=36))
    overlap_streak: int = 0
    assessed_frame: int = -2


class Tracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def step(self, detections, index, timestamp=None):
        remaining = list(self.tracks)
        for high in (True, False):
            current = [
                item
                for item in detections
                if (item.score >= (0.26 if item.label in MOTOR_VEHICLES else 0.32))
                == high
            ]
            cost = np.ones((len(remaining), len(current)))
            for row, key in enumerate(remaining):
                track = self.tracks[key]
                prediction = track.detection.box + track.velocity * (index - track.seen)
                for col, detection in enumerate(current):
                    if track.detection.label == detection.label:
                        cost[row, col] = 1 - overlap(prediction, detection.box)
                    elif (
                        track.detection.label in AUTOMOBILES
                        and detection.label in AUTOMOBILES
                    ):
                        cost[row, col] = 1.12 - overlap(prediction, detection.box)
            used_rows, used_cols = set(), set()
            for row, col in zip(*linear_sum_assignment(cost)):
                if cost[row, col] > 0.75:
                    continue
                track = self.tracks[remaining[row]]
                detection = current[col]
                velocity = (detection.box - track.detection.box) / (index - track.seen)
                track.velocity = 0.5 * (track.velocity + velocity)
                track.detection, track.seen = detection, index
                used_cols.add(col)
                used_rows.add(row)
            remaining = [
                key for row, key in enumerate(remaining) if row not in used_rows
            ]
            if high:
                for col, detection in enumerate(current):
                    if col not in used_cols:
                        key = self.next_id
                        self.next_id += 1
                        self.tracks[key] = Track(key, detection, index)
        self.tracks = {
            key: track for key, track in self.tracks.items() if index - track.seen <= 5
        }
        visible = []
        for track in self.tracks.values():
            if track.seen != index:
                continue
            point = ground_point(track.detection.box)
            velocity = (
                (point - track.history[-1][1][:2])
                / ((index - track.history[-1][0]) * DT)
                if track.history
                else np.zeros(2)
            )
            size = track.detection.box[2:] - track.detection.box[:2]
            track.history.append((index, np.concatenate((point, velocity, size))))
            track.trajectory.append(point.tolist())
            track.observations.append(
                (index * DT if timestamp is None else timestamp, track.detection.box)
            )
            visible.append(track)
        return visible


class SharedModels:
    def __init__(self):
        self.lock = Lock()
        self.detector = Detector()
        self.learned_overlap = load_overlap() if OVERLAP_CHECKPOINT.is_file() else None
        self.forecast = None
        self.segmenter = None
        self.depth = None
        if CHECKPOINT.is_file():
            self.forecast = DriveForesightNet().eval()
            payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            if payload["kind"] != "synthetic_smoke" or payload.get("version") != 2:
                raise ValueError("Unsupported forecast checkpoint provenance")
            self.forecast.load_state_dict(payload["state"])
        if (ROOT / "segformer/config.json").is_file():
            from transformers import (
                AutoImageProcessor,
                SegformerForSemanticSegmentation,
            )

            local = ROOT / "segformer"
            self.segmenter = (
                AutoImageProcessor.from_pretrained(local),
                SegformerForSemanticSegmentation.from_pretrained(local).eval(),
            )
        if (ROOT / "depth/config.json").is_file():
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            local = ROOT / "depth"
            self.depth = (
                AutoImageProcessor.from_pretrained(local),
                AutoModelForDepthEstimation.from_pretrained(local).eval(),
            )


def annotate(frame, packet):
    result = frame.copy()
    height, width = frame.shape[:2]
    for polygon in packet["road"]:
        points = np.asarray(polygon) * [width, height]
        cv2.fillPoly(result, [points.astype(np.int32)], (100, 110, 0))
    result = cv2.addWeighted(result, 0.35, frame, 0.65, 0)
    for item in packet["objects"]:
        x1, y1, x2, y2 = (
            np.asarray(item["box"]) * [width, height, width, height]
        ).astype(int)
        cv2.rectangle(result, (x1, y1), (x2, y2), (220, 205, 47), 2)
        cv2.putText(
            result,
            f"{item['label']} #{item['id']}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 205, 47),
            1,
            cv2.LINE_AA,
        )
    return result


class Scene:
    def __init__(
        self, models, profile="lite", *, forecast_enabled=True, overlap_enabled=True
    ):
        self.models = models
        self.forecast_model = models.forecast if forecast_enabled else None
        self.overlap_model = (
            getattr(models, "learned_overlap", None) if overlap_enabled else None
        )
        self.width, self.fps, self.max_objects, self.mask_interval = PROFILES[profile]
        self.tracker = Tracker()
        self.reset()

    def reset(self):
        self.tracker.tracks.clear()
        self.index = 0
        self.road = []
        self.depth = None
        self.previous_gray = None
        self.semantic_mask = None
        self.depth_map = None
        self.semantic_frame = None
        self.depth_frame = None
        self.depth_bounds = None

    @torch.inference_mode()
    def process(self, frame, timestamp=None):
        height, width = frame.shape[:2]
        if width > self.width:
            frame = cv2.resize(
                frame, (self.width, max(1, round(height * self.width / width)))
            )
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        flow = None
        flow_vectors = []
        if self.previous_gray is not None:
            field = cv2.calcOpticalFlowFarneback(
                self.previous_gray, gray, None, 0.5, 2, 13, 2, 5, 1.1, 0
            )
            flow = float(np.median(np.linalg.norm(field, axis=-1)))
            flow_vectors = sample_flow(field)
        self.previous_gray = gray
        with self.models.lock:
            detections = self.models.detector.predict(frame)
            tracks = self.tracker.step(detections, self.index, timestamp)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            refresh_layers = self.index % min(2, self.mask_interval) == 0
            if self.models.segmenter and refresh_layers:
                processor, model = self.models.segmenter
                image = cv2.resize(rgb, (384, 224))
                labels = model(
                    **processor(images=image, do_resize=False, return_tensors="pt")
                )
                classes = labels.logits[0].argmax(0).numpy()
                self.road = road_polygons(classes == 0)
                self.semantic_mask = png_data(CITYSCAPES_COLORS[classes, ::-1])
                self.semantic_frame = self.index
            if self.models.depth and refresh_layers:
                processor, model = self.models.depth
                image = cv2.resize(rgb, (378, 224))
                depth = model(
                    **processor(images=image, do_resize=False, return_tensors="pt")
                )
                raw = depth.predicted_depth[0].numpy()
                bounds = np.percentile(raw, [2, 98])
                if self.depth_bounds is not None:
                    bounds = self.depth_bounds * 0.65 + bounds * 0.35
                self.depth_bounds = bounds
                lower, upper = bounds
                self.depth = ((raw - lower) / max(float(upper - lower), 1e-6)).clip(
                    0, 1
                )
                small = cv2.resize(self.depth, (96, 54), interpolation=cv2.INTER_AREA)
                self.depth_map = png_data(np.rint(small * 255).astype(np.uint8))
                self.depth_frame = self.index
            objects, risk = self.forecast(tracks, rgb)
            if self.overlap_model is not None:
                vehicles = [
                    track for track in tracks if track.detection.label in MOTOR_VEHICLES
                ]
                scores = score_tracks(self.overlap_model, vehicles, self.index, rgb)
                for item in objects:
                    score = scores.get(item["id"])
                    if score is not None:
                        item["learned_overlap"] = {
                            "score": score,
                            "flagged": score >= OVERLAP_THRESHOLD,
                        }
        self.index += 1
        return frame, {
            "objects": objects,
            "road": self.road,
            "risk": risk,
            "learned_overlap_available": self.overlap_model is not None,
            "optical_flow": flow,
            "flow_vectors": flow_vectors,
            "semantic_mask": self.semantic_mask,
            "depth_map": self.depth_map,
            "semantic_age_frames": self.index - 1 - self.semantic_frame
            if self.semantic_frame is not None
            else None,
            "depth_age_frames": self.index - 1 - self.depth_frame
            if self.depth_frame is not None
            else None,
            "coordinate_system": "relative_plane",
            "coordinate_units": "unitless",
            "calibration": "uncalibrated",
            "estimated_ttc": None,
            "model_version": "yolox-tiny-0.1.1rc0",
            "forecast_model": "synthetic_smoke"
            if self.forecast_model
            else "unavailable",
            "segmentation_available": self.models.segmenter is not None,
            "depth_available": self.models.depth is not None,
        }

    def forecast(self, tracks, rgb):
        objects = []
        for item in tracks:
            data = item.detection
            point = item.history[-1][1][:2].tolist()
            assessment = assess(
                data.label, item.observations, rgb.shape[1] / rgb.shape[0]
            )
            if assessment["overlap"] == "possible":
                item.overlap_streak = (
                    item.overlap_streak + 1
                    if item.assessed_frame == self.index - 1
                    else 1
                )
                if item.overlap_streak < 2:
                    assessment["overlap"] = "unclear"
                    assessment["reason"] = (
                        "Checking a possible overlap across consecutive frames."
                    )
            else:
                item.overlap_streak = 0
            item.assessed_frame = self.index
            depth = None
            if self.depth is not None:
                height, width = self.depth.shape
                x = int((data.box[0] + data.box[2]) * 0.5 * (width - 1))
                y = int((data.box[1] + data.box[3]) * 0.5 * (height - 1))
                depth = float(self.depth[y, x])
            objects.append(
                {
                    "id": item.id,
                    "box": data.box.tolist(),
                    "label": data.label,
                    "confidence": data.score,
                    "position": point,
                    "relative_inverse_depth": depth,
                    "history": [features[:2].tolist() for _, features in item.history],
                    "trajectory_history": list(item.trajectory),
                    "futures": [],
                    "mode_probabilities": [],
                    "mode_entropy": None,
                    "assessment": assessment,
                }
            )
        if (
            not self.forecast_model
            or not tracks
            or max(len(t.history) for t in tracks) < CONTEXT
        ):
            return objects, None
        ranked = sorted(
            range(len(tracks)),
            key=lambda idx: (len(tracks[idx].history), tracks[idx].detection.score),
            reverse=True,
        )[: self.max_objects]
        history = torch.zeros(1, CONTEXT, len(ranked), 6)
        observed = torch.zeros(1, CONTEXT, len(ranked), dtype=torch.bool)
        for actor, index in enumerate(ranked):
            track = tracks[index]
            for frame, features in track.history:
                offset = frame - self.index + CONTEXT - 1
                if offset >= 0:
                    history[0, offset, actor] = torch.from_numpy(features)
                    observed[0, offset, actor] = True
        image = (
            torch.from_numpy(cv2.resize(rgb, (48, 48))).permute(2, 0, 1)[None].float()
            / 255
        )
        paths, scores, risk = self.forecast_model(history, observed, image)
        probabilities = scores.softmax(-1)
        entropy = -(probabilities * scores.log_softmax(-1)).sum(-1)
        for idx, index in enumerate(ranked):
            item, track = objects[index], tracks[index]
            if len(track.history) >= CONTEXT:
                item["futures"] = paths[0, idx].tolist()
                item["mode_probabilities"] = probabilities[0, idx].tolist()
                item["mode_entropy"] = entropy[0, idx].item()
        return objects, dict(zip(("0.8", "1.6", "2.4"), risk[0].sigmoid().tolist()))


def road_polygons(mask):
    height, width = mask.shape
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [
        (cv2.approxPolyDP(contour, 0.8, True)[:, 0] / [width, height]).tolist()
        for contour in contours
        if cv2.contourArea(contour) >= 6
    ]
