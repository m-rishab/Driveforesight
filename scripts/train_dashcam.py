"""Train and compare a per-vehicle overlap model on source-separated dashcam clips."""

import argparse
import json
import subprocess
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from urllib.request import Request, urlopen

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from driveforesight.assets import digest
from driveforesight.dashcam_overlap import (
    MIN_OBSERVATIONS,
    OVERLAP_CHECKPOINT,
    OVERLAP_HORIZON,
    OVERLAP_THRESHOLD,
    DashcamOverlapNet,
    input_tracks,
    load_overlap,
)
from driveforesight.forecast import device
from driveforesight.perception import (
    CHECKPOINT,
    MOTOR_VEHICLES,
    Detector,
    Scene,
    overlap,
)
from driveforesight.video import VideoReader, probe

TRUCK_SOURCE = (
    "https://upload.wikimedia.org/wikipedia/commons/"
    "b/ba/The_speeding_car_rear-ended_into_the_truck_in_front%2C_and_the_front_hood_was_blown_open.webm"
)
TRUCK_HASH = "2fd641b0471cf5507a81d1902381e4c50003bb2ca089e4115a0f2ce94515f422"


def acquire_truck(path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    source = path.with_suffix(".webm")
    request = Request(
        TRUCK_SOURCE, headers={"User-Agent": "DriveForesightResearch/0.1"}
    )
    try:
        with urlopen(request, timeout=90) as response:
            source.write_bytes(response.read())
        if digest(source) != TRUCK_HASH:
            raise ValueError("Downloaded footage does not match the annotated source")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                "15",
                "-i",
                str(source),
                "-t",
                "7.2",
                "-an",
                "-map_metadata",
                "-1",
                "-vf",
                "scale=960:-2",
                "-c:v",
                "libx264",
                "-crf",
                "22",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )
    finally:
        source.unlink(missing_ok=True)


def validate_split(clips):
    used = {}
    for clip in clips:
        split = clip["split"]
        group = clip["recording"]
        if split not in {"train", "test"} or used.setdefault(group, split) != split:
            raise ValueError(f"Invalid split or recording crosses splits: {group}")


def matched_target(spec, timestamp, actors):
    anchors = np.asarray(spec["boxes"])
    if timestamp < anchors[0, 0] - 1e-6 or timestamp > anchors[-1, 0] + 1e-6:
        return None
    box = np.array(
        [
            np.interp(timestamp, anchors[:, 0], anchors[:, column])
            for column in range(1, 5)
        ]
    )
    best = max(
        ((overlap(box, np.asarray(actor["box"])), actor["id"]) for actor in actors),
        default=(0, None),
    )
    return best[1] if best[0] >= 0.4 else None


def collect(detector, clip):
    source = Path(clip["path"])
    if clip["key"] == "truck-impact":
        acquire_truck(source)
    info = probe(source)
    models = SimpleNamespace(
        detector=detector, lock=Lock(), depth=None, segmenter=None, forecast=None
    )
    scene = Scene(models, overlap_enabled=False)
    end = (
        clip["impact_interval_s"][0]
        if "impact_interval_s" in clip
        else info.duration - OVERLAP_HORIZON
    )
    rows = []
    with VideoReader(source, info, scene.width, scene.fps) as video:
        for index in range(int(end * scene.fps) + 1):
            decoded = video.read()
            timestamp = index / scene.fps
            if decoded is None or timestamp >= end:
                break
            frame, packet = scene.process(decoded, timestamp)
            actors = [
                actor for actor in packet["objects"] if actor["label"] in MOTOR_VEHICLES
            ]
            current = [scene.tracker.tracks[actor["id"]] for actor in actors]
            ordered, inputs, observed, image = input_tracks(
                current, index, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )
            by_id = {actor["id"]: actor for actor in actors}
            target = (
                matched_target(clip, timestamp, actors) if "boxes" in clip else None
            )
            positive = "boxes" in clip and end - timestamp <= OVERLAP_HORIZON + 1e-6
            labels = torch.full((observed.shape[1],), -1.0)
            heuristic = torch.zeros_like(labels, dtype=torch.bool)
            for slot, track in enumerate(ordered):
                if observed[:, slot].sum() < MIN_OBSERVATIONS:
                    continue
                if "boxes" in clip and track.id != target:
                    continue
                labels[slot] = float(positive)
                heuristic[slot] = by_id[track.id]["assessment"]["overlap"] == "possible"
            rows.append((inputs, observed, image, labels, heuristic, timestamp))
    return rows


def stack(rows, accelerator):
    return tuple(
        torch.stack(column).to(accelerator)
        for column in zip(*(row[:5] for row in rows))
    )


def train(model, rows, accelerator, epochs):
    tracks, observed, images, labels, _ = stack(rows, accelerator)
    use = (labels >= 0).any(1)
    positive = (labels == 1).sum()
    negative = (labels == 0).sum()
    if not positive or not negative:
        raise ValueError("Training needs matched positive and negative tracks")
    weights = negative / positive
    trainer = torch.optim.AdamW(model.parameters(), lr=0.0007)
    available = use.nonzero().flatten()
    model.train()
    losses = []
    for _ in range(epochs):
        loss_sum = 0.0
        for batch in available[
            torch.randperm(len(available), device=accelerator)
        ].split(16):
            values = model(tracks[batch], observed[batch], images[batch])
            expected = labels[batch]
            valid = expected >= 0
            loss = F.binary_cross_entropy_with_logits(
                values[valid], expected[valid], pos_weight=weights
            )
            trainer.zero_grad()
            loss.backward()
            trainer.step()
            loss_sum += loss.item()
        losses.append(loss_sum / len(available.split(16)))
    return {
        "positive": int(positive),
        "negative": int(negative),
        "epochs": epochs,
        "loss": losses,
    }


@torch.inference_mode()
def compare(model, clips, accelerator):
    report = {}
    all_labels = []
    all_scores = []
    for spec, rows in clips:
        tracks, observed, images, labels, heuristic = stack(rows, accelerator)
        scores = torch.cat(
            [
                model(x, seen, rgb).sigmoid()
                for x, seen, rgb in zip(
                    tracks.split(32), observed.split(32), images.split(32)
                )
            ]
        )
        valid, positives, negatives = labels >= 0, labels == 1, labels == 0
        learned = scores >= OVERLAP_THRESHOLD
        first = {}
        for name, flags in (("learned", learned), ("existing_rule", heuristic)):
            matching = (flags & positives).any(1).nonzero().flatten()
            time = rows[int(matching[0])][-1] if len(matching) else None
            first[name] = {
                "first_matched_warning_s": time,
                "seconds_before_contact": (
                    round(spec["impact_interval_s"][0] - time, 2)
                    if time is not None
                    else None
                ),
                "negative_frames_flagged": int((flags & negatives).any(1).sum()),
            }
        report[spec["key"]] = {
            "recording": spec["recording"],
            "impact_interval_s": spec.get("impact_interval_s"),
            "positive_vehicle_frames": int(positives.sum()),
            "negative_vehicle_frames": int(negatives.sum()),
            "negative_frames": int(negatives.any(1).sum()),
            "comparison": first,
        }
        all_labels.extend(labels[valid].cpu().tolist())
        all_scores.extend(scores[valid].cpu().tolist())
    return {
        "threshold": OVERLAP_THRESHOLD,
        "horizon_s": OVERLAP_HORIZON,
        "learned_vehicle_frame_ap": float(
            average_precision_score(all_labels, all_scores)
        )
        if len(set(all_labels)) == 2
        else None,
        "held_out_clips": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("testing/dashcam-model/clips.json")
    )
    parser.add_argument("--checkpoint", type=Path, default=OVERLAP_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(21)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    accelerator = device() if args.device == "auto" else torch.device("cpu")
    clips = json.loads(args.manifest.read_text())["clips"]
    validate_split(clips)
    detector = Detector()
    training, evaluation = [], []
    for clip in clips:
        rows = collect(detector, clip)
        print(
            f"{clip['split']} {clip['key']}: {len(rows)} pre-event video frames",
            flush=True,
        )
        if clip["split"] == "train":
            training.extend(rows)
        else:
            evaluation.append((clip, rows))
    model = DashcamOverlapNet().to(accelerator)
    init = "random"
    if CHECKPOINT.is_file() and not args.scratch:
        pretrained = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        model.backbone.load_state_dict(pretrained["state"])
        init = "synthetic checkpoint"
    stats = train(model, training, accelerator, args.epochs)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "real_dashcam_overlap_pilot",
            "version": 1,
            "state": model.state_dict(),
        },
        args.checkpoint,
    )
    saved = load_overlap(args.checkpoint).to(accelerator)
    report = {
        "seed": 21,
        "initialization": init,
        "training_clips": [spec["key"] for spec in clips if spec["split"] == "train"],
        "training": stats,
        **compare(saved, evaluation, accelerator),
    }
    out = args.checkpoint.with_suffix(".json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
