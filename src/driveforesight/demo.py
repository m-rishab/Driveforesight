"""Analyze a local recording and export annotated video plus frame metadata."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .perception import PROFILES, Scene, SharedModels, annotate
from .video import VideoReader, probe


def analyze(path, output, profile="lite", limit=None):
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    output.mkdir(exist_ok=True, parents=True)
    info = probe(path)
    scene = Scene(SharedModels(), profile)
    timings, tracks, road_frames, risk_frames = [], set(), 0, 0
    maximum_tracks = 0
    writer = None
    started = time.perf_counter()
    with (
        VideoReader(path, info, scene.width, scene.fps) as video,
        (output / "frames.jsonl").open("w") as metadata,
    ):
        try:
            while limit is None or len(timings) < limit:
                frame = video.read()
                if frame is None:
                    break
                before = time.perf_counter()
                frame, packet = scene.process(frame)
                timings.append(1000 * (time.perf_counter() - before))
                packet.update(
                    frame_id=len(timings) - 1, timestamp=(len(timings) - 1) / scene.fps
                )
                tracks.update(item["id"] for item in packet["objects"])
                maximum_tracks = max(maximum_tracks, len(packet["objects"]))
                road_frames += bool(packet["road"])
                risk_frames += packet["risk"] is not None
                height, width = frame.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(output / "annotated.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        scene.fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise ValueError("Cannot initialize MP4 output")
                annotated = annotate(frame, packet)
                writer.write(annotated)
                if len(timings) == 1:
                    cv2.imwrite(str(output / "annotated.jpg"), annotated)
                metadata.write(json.dumps(packet) + "\n")
        finally:
            if writer is not None:
                writer.release()
    if not timings:
        raise ValueError("No frames decoded")
    report = {
        "source": str(path),
        "profile": profile,
        "frames": len(timings),
        "sample_fps": scene.fps,
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "decode_inference_export_fps": len(timings) / (time.perf_counter() - started),
        "distinct_track_ids": len(tracks),
        "maximum_simultaneous_tracks": maximum_tracks,
        "road_mask_frames": road_frames,
        "experimental_risk_frames": risk_frames,
    }
    (output / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runtime/demo"))
    parser.add_argument("--profile", choices=PROFILES.keys(), default="lite")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(
        json.dumps(analyze(args.video, args.output, args.profile, args.limit), indent=2)
    )
