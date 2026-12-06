"""FastAPI service for single-process local research sessions."""

import asyncio
import base64
import csv
import gzip
import html
import json
import logging
import os
import sqlite3
import subprocess
import time
from collections import deque
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.staticfiles import StaticFiles

from .assets import ROOT
from .forecast import CONTEXT, device
from .perception import CHECKPOINT, PROFILES, Scene, SharedModels
from .video import VideoReader, probe

RUNTIME = Path(os.getenv("DF_RUNTIME", "runtime"))
LIMIT = 250 * 1024 * 1024
MAX_LIVE_FRAME = 2 * 1024 * 1024
API = "/api/v1"
TERMINAL = {"complete", "stopped", "failed"}
TESTING = Path("testing")
LOGGER = logging.getLogger("uvicorn.error")
Profile = Literal["lite", "balanced", "performance"]


class SessionRequest(BaseModel):
    video_id: str | None = None
    mode: Literal["upload", "live"] = "upload"
    profile: Profile = "lite"


class SeekRequest(BaseModel):
    timestamp: float = Field(ge=0, allow_inf_nan=False)


class ExportRequest(BaseModel):
    format: Literal["json", "csv", "events", "html"] = "json"


class ModelSelection(BaseModel):
    forecast: Literal["synthetic_smoke", "disabled"]


class MotionAssessment(BaseModel):
    direction: str
    closing: str
    gap_m: tuple[int, int] | None
    overlap: Literal["possible", "not_seen", "unclear"]
    reason: str
    motion_vector: tuple[float, float] | None


class LearnedOverlap(BaseModel):
    score: float
    flagged: bool


class RoadUser(BaseModel):
    id: int
    box: tuple[float, float, float, float]
    label: str
    confidence: float
    position: tuple[float, float]
    relative_inverse_depth: float | None
    history: list[tuple[float, float]]
    trajectory_history: list[tuple[float, float]]
    futures: list[list[tuple[float, float]]]
    mode_probabilities: list[float]
    mode_entropy: float | None
    assessment: MotionAssessment
    learned_overlap: LearnedOverlap | None = None


class TrackEvent(BaseModel):
    type: Literal["track_entered", "possible_overlap"]
    track_id: int
    label: str
    timestamp: float
    frame_id: int


class Frame(BaseModel):
    type: Literal["frame"] = "frame"
    session_id: str
    frame_id: int
    timestamp: float
    resolution: tuple[int, int]
    objects: list[RoadUser]
    road: list[list[list[float]]]
    risk: dict[str, float] | None
    learned_overlap_available: bool = False
    optical_flow: float | None
    flow_vectors: list[tuple[float, float, float, float]]
    semantic_mask: str | None
    depth_map: str | None
    semantic_age_frames: int | None
    depth_age_frames: int | None
    coordinate_system: str
    coordinate_units: str
    calibration: str
    estimated_ttc: float | None
    model_version: str
    forecast_model: str
    segmentation_available: bool
    depth_available: bool
    events: list[TrackEvent]
    inference_ms: float
    processing_fps: float
    dropped_frames: int
    image: str


def query(sql, parameters=()):
    with (
        closing(sqlite3.connect(RUNTIME / "project.sqlite3")) as connection,
        connection,
    ):
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(sql, parameters)]


def by_id(table, key):
    result = query(f"SELECT * FROM {table} WHERE id = ?", (key,))
    if not result:
        raise HTTPException(404, f"{table.rstrip('s').capitalize()} not found")
    return result[0]


def records(key):
    path = RUNTIME / "records" / f"{key}.jsonl"
    if path.exists():
        with path.open() as handle:
            yield from (json.loads(row) for row in handle)


@dataclass
class Active:
    key: str
    mode: str
    profile: str
    path: Path | None
    status: str = "created"
    scene: Scene | None = None
    subscribers: set = field(default_factory=set)
    latest: dict | None = None
    task: asyncio.Task | None = None
    seek: float | None = None
    revision: int = 0
    sample: int = 0
    seen_ids: set = field(default_factory=set)
    overlap_ids: set = field(default_factory=set)
    review_buffer: deque = field(default_factory=lambda: deque(maxlen=32))
    live_connected: bool = False
    dropped: int = 0
    wake: asyncio.Event = field(default_factory=asyncio.Event)

    def publish(self, message):
        if self.status in TERMINAL:
            self.latest = None
        elif message["type"] == "frame":
            self.latest = message
        for queue in self.subscribers:
            if queue.full():
                queue.get_nowait()
                self.dropped += 1
            queue.put_nowait(message)

    def transition(self, status, error=None):
        self.status = status
        query(
            "UPDATE sessions SET status=?, error=? WHERE id=?",
            (status, error, self.key),
        )
        self.publish({"type": "status", "status": status, "error": error})
        self.wake.set()


@asynccontextmanager
async def lifecycle(app):
    for directory in ("records", "uploads", "exports", "reviews"):
        (RUNTIME / directory).mkdir(parents=True, exist_ok=True)
    query(
        "CREATE TABLE IF NOT EXISTS videos (id TEXT PRIMARY KEY, name TEXT, path TEXT, duration REAL)"
    )
    query("""CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY, mode TEXT, profile TEXT, video_id TEXT,
        status TEXT, error TEXT, created REAL
    )""")
    query(
        "CREATE TABLE IF NOT EXISTS exports (id TEXT PRIMARY KEY, format TEXT, session_id TEXT)"
    )
    query(
        "UPDATE sessions SET status='stopped' WHERE status IN ('running','paused','created')"
    )
    app.state.active = {}
    app.state.models = None
    app.state.forecast_enabled = True
    app.state.model_lock = asyncio.Lock()
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    yield
    tasks = []
    for active in app.state.active.values():
        if active.status not in TERMINAL:
            active.transition("stopped")
        if active.task is not None:
            tasks.append(active.task)
    await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="DriveForesight AI", version="0.1.0", lifespan=lifecycle)


async def models():
    async with app.state.model_lock:
        if app.state.models is None:
            try:
                app.state.models = await asyncio.to_thread(SharedModels)
            except Exception as error:
                LOGGER.exception("Analysis failure at model initialization")
                raise HTTPException(
                    503, "Model initialization failed. Check the backend log."
                ) from error
    return app.state.models


def active_session(key):
    active = app.state.active.get(key)
    if active is None:
        by_id("sessions", key)
        raise HTTPException(409, "Session is historical")
    return active


def inspect_video(path):
    try:
        info = probe(path)
        with VideoReader(path, info, 320, 5) as reader:
            return info.duration if reader.read() is not None else None
    except (ValueError, KeyError, IndexError, OSError, subprocess.SubprocessError):
        return None


async def emit(active, image, timestamp, live=False):
    started = time.perf_counter()
    revision = active.revision
    frame, analysis = await process_frame(active, image, timestamp)
    if (
        active.status in TERMINAL
        or active.revision != revision
        or (live and active.status != "running")
    ):
        return
    encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not encoded:
        raise AnalysisError("Frame encoding")
    current = {item["id"] for item in analysis["objects"]}
    events = [
        {
            "type": "track_entered",
            "track_id": item["id"],
            "label": item["label"],
            "timestamp": timestamp,
            "frame_id": active.sample,
        }
        for item in analysis["objects"]
        if item["id"] not in active.seen_ids
    ]
    active.seen_ids.update(current)
    overlap = {
        item["id"]
        for item in analysis["objects"]
        if item["assessment"]["overlap"] == "possible"
    }
    events.extend(
        {
            "type": "possible_overlap",
            "track_id": item["id"],
            "label": item["label"],
            "timestamp": timestamp,
            "frame_id": active.sample,
        }
        for item in analysis["objects"]
        if item["id"] in overlap - active.overlap_ids
    )
    active.overlap_ids = overlap
    latency = time.perf_counter() - started
    packet = Frame(
        session_id=active.key,
        frame_id=active.sample,
        timestamp=timestamp,
        resolution=(frame.shape[1], frame.shape[0]),
        inference_ms=latency * 1000,
        processing_fps=1 / latency,
        dropped_frames=active.dropped,
        events=events,
        image=base64.b64encode(data).decode("ascii"),
        **analysis,
    ).model_dump()
    active.sample += 1
    metadata = {key: value for key, value in packet.items() if key != "image"}
    try:
        for event in packet["events"]:
            if event["type"] == "possible_overlap":
                save_warning(active, packet, event)
        with (RUNTIME / "records" / f"{active.key}.jsonl").open("a") as journal:
            journal.write(json.dumps(metadata) + "\n")
    except OSError as error:
        raise AnalysisError("Session storage") from error
    active.review_buffer.append(packet)
    active.publish(packet)
    return packet


def warning_path(key, frame_id, track_id):
    return RUNTIME / "reviews" / key / f"{frame_id}-{track_id}.json.gz"


def save_warning(active, packet, event):
    earliest = packet["timestamp"] - 2.05
    preceding = [
        frame
        for frame in active.review_buffer
        if earliest <= frame["timestamp"] < packet["timestamp"]
    ]
    lead_up = next(
        (
            frame
            for frame in preceding
            if any(actor["id"] == event["track_id"] for actor in frame["objects"])
        ),
        None,
    )
    path = warning_path(active.key, event["frame_id"], event["track_id"])
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as output:
        json.dump(
            {
                "warning": event,
                "frame": packet,
                "lead_up": lead_up,
                "context_start": preceding[0] if preceding else None,
            },
            output,
        )
    temporary.replace(path)


async def uploaded(active):
    try:
        info = await asyncio.to_thread(probe, active.path)
        fps = active.scene.fps
        target = 0.0
        while active.status not in TERMINAL:
            seek_preview = active.seek is not None
            warm_frames = 0
            if seek_preview:
                target, active.seek = active.seek, None
                active.review_buffer.clear()
                active.overlap_ids.clear()
                warm_frames = min(CONTEXT - 1, int(target * fps))
                active.scene.reset()
            sample_index = 0
            origin = target - warm_frames / fps
            with VideoReader(
                active.path, info, active.scene.width, fps, origin
            ) as reader:
                while active.status not in TERMINAL and active.seek is None:
                    if active.status == "paused" and not seek_preview:
                        active.wake.clear()
                        await active.wake.wait()
                        continue
                    image = await asyncio.to_thread(reader.read)
                    if image is None:
                        active.transition("complete")
                        break
                    if active.seek is not None or active.status in TERMINAL:
                        break
                    if sample_index < warm_frames:
                        await process_frame(active, image, origin + sample_index / fps)
                        sample_index += 1
                        continue
                    started = time.perf_counter()
                    await emit(
                        active, image, target + (sample_index - warm_frames) / fps
                    )
                    seek_preview = False
                    sample_index += 1
                    await asyncio.sleep(
                        max(0, 1 / fps - (time.perf_counter() - started))
                    )
    except Exception as error:
        if active.status not in TERMINAL:
            report_failure(active, error, "Video decoding")


class AnalysisError(RuntimeError):
    pass


async def process_frame(active, image, timestamp):
    try:
        return await asyncio.to_thread(active.scene.process, image, timestamp)
    except Exception as error:
        raise AnalysisError("Frame inference") from error


def report_failure(active, error, fallback):
    stage = str(error) if isinstance(error, AnalysisError) else fallback
    LOGGER.exception("Session %s failed at %s", active.key, stage)
    active.transition("failed", f"{stage} failed. Backend log reference: {active.key}.")


@app.get(API + "/health")
def health():
    return {"status": "ok"}


@app.get(API + "/ready")
def ready():
    if not (ROOT / "yolox_tiny.onnx").is_file():
        raise HTTPException(503, "Run python -m driveforesight.assets")
    return {"status": "ready", "models_loaded": app.state.models is not None}


@app.get(API + "/system/info")
def system_info():
    return {
        "training_device": str(device()),
        "perception_device": "cpu",
        "profiles": list(PROFILES),
    }


@app.get(API + "/models")
@app.get(API + "/models/status")
def model_status():
    return {
        "detector": "YOLOX-Tiny"
        if (ROOT / "yolox_tiny.onnx").is_file()
        else "unavailable",
        "segmentation": "SegFormer-B0"
        if (ROOT / "segformer/config.json").is_file()
        else "unavailable",
        "depth": "Depth Anything V2 Small"
        if (ROOT / "depth/config.json").is_file()
        else "unavailable",
        "forecast": "synthetic_smoke" if CHECKPOINT.is_file() else "unavailable",
        "calibration": "uncalibrated",
        "selection": "synthetic_smoke"
        if app.state.forecast_enabled and CHECKPOINT.is_file()
        else "disabled",
    }


@app.post(API + "/models/select")
async def select_model(selection: ModelSelection):
    if selection.forecast == "synthetic_smoke" and not CHECKPOINT.is_file():
        raise HTTPException(409, "Train a synthetic checkpoint first")
    app.state.forecast_enabled = selection.forecast == "synthetic_smoke"
    return model_status()


@app.get(API + "/models/metrics")
def model_metrics():
    path = CHECKPOINT.parent / "smoke-metrics.json"
    return json.loads(path.read_text()) if path.is_file() else {"status": "unavailable"}


@app.post(API + "/videos/upload", status_code=201)
async def upload(file: UploadFile):
    key = uuid4().hex
    name = Path(file.filename or "source").name
    suffix = Path(name).suffix.lower()
    if suffix not in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
        raise HTTPException(415, "Unsupported video extension")
    path = RUNTIME / "uploads" / (key + suffix)
    stored = False
    try:
        total = 0
        with path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > LIMIT:
                    raise HTTPException(413, "Video exceeds the 250 MiB limit")
                output.write(chunk)
        duration = await asyncio.to_thread(inspect_video, path)
        if duration is None:
            raise HTTPException(
                422, "Video cannot be decoded within the supported resolution"
            )
        query(
            "INSERT INTO videos VALUES (?, ?, ?, ?)", (key, name, str(path), duration)
        )
        stored = True
        return {"id": key, "name": name, "duration": duration}
    finally:
        await file.close()
        if not stored:
            path.unlink(missing_ok=True)


def sample_catalog():
    return {
        "trajectory-lane-change": (
            "Trajectory test · lane change",
            TESTING / "local-trajectory" / "lane-change.mp4",
        ),
        "trajectory-follow-traffic": (
            "Trajectory test · following traffic",
            TESTING / "local-trajectory" / "follow-traffic.mp4",
        ),
        "dashcam-highway": (
            "Highway dashcam · Annapolis",
            TESTING / "dashcam-highway.mp4",
        ),
        "dashcam-town": ("Town dashcam · Kranj", TESTING / "dashcam-town.mp4"),
        "dashcam-collision": (
            "Collision test · cut-in",
            TESTING / "dashcam-collision.mp4",
        ),
        "sample": ("Street traffic in San Francisco", ROOT / "street.webm"),
    }


@app.post(API + "/videos/sample", status_code=201)
async def sample(clip: str = "sample"):
    entry = sample_catalog().get(clip)
    if entry is None:
        raise HTTPException(404, "Unknown test clip")
    name, path = entry
    if not path.is_file():
        raise HTTPException(404, "Test clip is missing from the local video collection")
    duration = await asyncio.to_thread(inspect_video, path)
    if duration is None:
        raise HTTPException(422, "Sample cannot be decoded")
    query(
        "INSERT OR IGNORE INTO videos VALUES (?, ?, ?, ?)",
        (clip, name, str(path), duration),
    )
    return {
        "id": clip,
        "name": name,
        "duration": duration,
    }


@app.get(API + "/videos")
def videos():
    return query("SELECT id, name, duration FROM videos ORDER BY name")


@app.get(API + "/videos/{key}")
def video(key: str):
    return {
        field: value for field, value in by_id("videos", key).items() if field != "path"
    }


@app.delete(API + "/videos/{key}")
def delete_video(key: str):
    item = by_id("videos", key)
    if key in sample_catalog():
        raise HTTPException(409, "Bundled test clips are managed in the project files")
    if query(
        "SELECT id FROM sessions WHERE video_id=? AND status IN ('created','paused','running')",
        (key,),
    ):
        raise HTTPException(409, "Stop active sessions before deleting this video")
    Path(item["path"]).unlink(missing_ok=True)
    query("DELETE FROM videos WHERE id=?", (key,))
    return {"id": key, "status": "deleted"}


@app.post(API + "/sessions", status_code=201)
async def session_create(payload: SessionRequest):
    path = None
    if payload.mode == "upload":
        path = Path(by_id("videos", payload.video_id)["path"])
    elif payload.video_id is not None:
        raise HTTPException(422, "Live mode does not accept a video ID")
    key = uuid4().hex
    app.state.active = {
        id_: active
        for id_, active in app.state.active.items()
        if active.status not in TERMINAL
    }
    if len(app.state.active) >= 4:
        raise HTTPException(429, "Local session limit reached")
    app.state.active[key] = Active(key, payload.mode, payload.profile, path)
    query(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, 'created', NULL, ?)",
        (
            key,
            payload.mode,
            payload.profile,
            payload.video_id,
            time.time(),
        ),
    )
    return by_id("sessions", key)


@app.get(API + "/sessions")
def sessions():
    return query("SELECT * FROM sessions ORDER BY created DESC")


@app.get(API + "/sessions/{key}")
def session(key: str):
    return by_id("sessions", key)


@app.post(API + "/sessions/{key}/start")
async def start(key: str):
    active = active_session(key)
    if active.status != "created":
        raise HTTPException(409, "Session already started")
    loaded = await models()
    if active.status != "created":
        raise HTTPException(409, "Session changed while models loaded")
    active.scene = Scene(
        loaded, active.profile, forecast_enabled=app.state.forecast_enabled
    )
    active.transition("running")
    if active.mode == "upload":
        active.task = asyncio.create_task(uploaded(active))
    return by_id("sessions", key)


@app.post(API + "/sessions/{key}/pause")
async def pause(key: str):
    active = active_session(key)
    if active.status != "running":
        raise HTTPException(409, "Session is not running")
    active.transition("paused")
    return by_id("sessions", key)


@app.post(API + "/sessions/{key}/resume")
async def resume(key: str):
    active = active_session(key)
    if active.status != "paused":
        raise HTTPException(409, "Session is not paused")
    active.transition("running")
    return by_id("sessions", key)


@app.post(API + "/sessions/{key}/seek")
async def seek(key: str, payload: SeekRequest):
    active = active_session(key)
    if active.mode != "upload" or active.status not in {"running", "paused"}:
        raise HTTPException(409, "Seek requires an active uploaded video")
    duration = video(by_id("sessions", key)["video_id"])["duration"]
    if duration and payload.timestamp >= duration:
        raise HTTPException(422, "Timestamp is outside the video")
    active.seek = payload.timestamp
    active.revision += 1
    active.latest = None
    for queue in active.subscribers:
        while not queue.empty():
            queue.get_nowait()
    active.wake.set()
    return by_id("sessions", key)


@app.post(API + "/sessions/{key}/stop")
async def stop(key: str):
    active = active_session(key)
    if active.status not in TERMINAL:
        active.transition("stopped")
    return by_id("sessions", key)


@app.get(API + "/sessions/{key}/events")
def events(key: str):
    by_id("sessions", key)
    return [event for packet in records(key) for event in packet["events"]]


@app.get(API + "/sessions/{key}/warnings/{frame_id}/{track_id}")
def warning_review(key: str, frame_id: int, track_id: int):
    by_id("sessions", key)
    path = warning_path(key, frame_id, track_id)
    if not path.is_file():
        raise HTTPException(
            404, "No saved review for this warning. Run the clip again to capture it."
        )
    return FileResponse(
        path,
        media_type="application/json",
        headers={
            "Content-Encoding": "gzip",
            "Cache-Control": "no-store",
        },
    )


@app.get(API + "/sessions/{key}/metrics")
def metrics(key: str):
    by_id("sessions", key)
    latencies = [packet["inference_ms"] for packet in records(key)]
    return {
        "processed_frames": len(latencies),
        "median_ms": float(np.median(latencies)) if latencies else None,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
    }


@app.post(API + "/sessions/{key}/export", status_code=201)
def export(key: str, options: ExportRequest):
    metadata = by_id("sessions", key)
    export_id = uuid4().hex
    destination = RUNTIME / "exports" / export_id
    if options.format == "json":
        with destination.open("w") as handle:
            handle.write(
                json.dumps(
                    {
                        "session": metadata,
                        "research_only": True,
                        "forecast_provenance": "mathematical simulation",
                    }
                )[:-1]
            )
            handle.write(', "frames": [')
            for index, row in enumerate(records(key)):
                if index:
                    handle.write(",")
                handle.write(json.dumps(row))
            handle.write("]}\n")
    elif options.format == "html":
        with destination.open("w") as handle:
            handle.write('<!doctype html><html lang="en"><meta charset="utf-8">')
            handle.write(
                "<title>DriveForesight analysis</title><h1>DriveForesight analysis</h1>"
            )
            handle.write(
                "<p>Research use. Scores use a synthetic, uncalibrated checkpoint when available.</p>"
            )
            handle.write(
                f"<p>{html.escape(key)} · {html.escape(metadata['profile'])}</p>"
            )
            handle.write(
                "<table><thead><tr><th>Seconds</th><th>Event</th><th>Track</th></tr></thead><tbody>"
            )
            for event in events(key):
                event_label = (
                    "Possible overlap"
                    if event["type"] == "possible_overlap"
                    else "Track entered"
                )
                handle.write(
                    f"<tr><td>{event['timestamp']:.2f}</td><td>{event_label}</td>"
                    f"<td>{html.escape(event['label'])} #{event['track_id']}</td></tr>"
                )
            handle.write("</tbody></table></html>")
    else:
        with destination.open("w", newline="") as handle:
            writer = csv.writer(handle)
            if options.format == "events":
                writer.writerow(["timestamp", "frame_id", "type", "track_id", "label"])
                for row in events(key):
                    writer.writerow(
                        [
                            row[field]
                            for field in (
                                "timestamp",
                                "frame_id",
                                "type",
                                "track_id",
                                "label",
                            )
                        ]
                    )
            else:
                writer.writerow(
                    [
                        "timestamp",
                        "frame_id",
                        "risk_0.8",
                        "risk_1.6",
                        "risk_2.4",
                        "calibration",
                    ]
                )
                for row in records(key):
                    risk = row["risk"] or {}
                    writer.writerow(
                        [
                            row["timestamp"],
                            row["frame_id"],
                            *(risk.get(k) for k in ("0.8", "1.6", "2.4")),
                            row["calibration"],
                        ]
                    )
    query("INSERT INTO exports VALUES (?, ?, ?)", (export_id, options.format, key))
    return {"id": export_id, "url": f"{API}/exports/{export_id}"}


@app.get(API + "/exports/{key}")
def export_file(key: str):
    item = by_id("exports", key)
    suffix = {"json": "json", "html": "html"}.get(item["format"], "csv")
    return FileResponse(
        RUNTIME / "exports" / key, filename=f"driveforesight-{item['format']}.{suffix}"
    )


def same_origin(socket):
    origin = socket.headers.get("origin")
    host = socket.headers.get("host")
    allowed = {
        f"http://{host}",
        f"https://{host}",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    }
    return origin is None or origin in allowed


@app.websocket("/ws/v1/sessions/{key}")
async def stream(socket: WebSocket, key: str):
    active = app.state.active.get(key)
    if active is None or not same_origin(socket):
        await socket.close(1008)
        return
    await socket.accept()
    queue = asyncio.Queue(maxsize=2)
    active.subscribers.add(queue)
    try:
        initial = {"type": "status", "status": active.status}
        if active.status == "failed":
            initial["error"] = by_id("sessions", key)["error"]
        await socket.send_json(initial)
        if active.latest:
            await socket.send_json(active.latest)
        while active.status not in TERMINAL or not queue.empty():
            try:
                packet = await asyncio.wait_for(queue.get(), timeout=4)
            except TimeoutError:
                packet = {"type": "heartbeat"}
            await socket.send_json(packet)
            if packet.get("status") in TERMINAL:
                break
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass
    finally:
        active.subscribers.discard(queue)


@app.websocket("/ws/v1/sessions/{key}/input")
async def live_input(socket: WebSocket, key: str):
    active = app.state.active.get(key)
    if (
        active is None
        or active.mode != "live"
        or active.live_connected
        or active.status != "running"
        or not same_origin(socket)
    ):
        await socket.close(1008)
        return
    active.live_connected = True
    started = time.monotonic()
    await socket.accept()
    try:
        while active.status not in TERMINAL:
            payload = await socket.receive_bytes()
            if len(payload) > MAX_LIVE_FRAME:
                await socket.close(1009)
                break
            frame = cv2.imdecode(
                np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if frame is None or frame.size > 1920 * 1080 * 3:
                await socket.send_json(
                    {"type": "error", "message": "Invalid camera frame"}
                )
                continue
            if active.status == "running":
                await emit(active, frame, time.monotonic() - started, live=True)
            await socket.send_json({"type": "ack"})
    except WebSocketDisconnect:
        pass
    except Exception as error:
        report_failure(active, error, "Live camera input")
    finally:
        active.live_connected = False
        if active.status not in TERMINAL:
            active.transition("stopped")


static = Path("frontend/dist")
if static.is_dir():
    app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
