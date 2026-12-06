"""Compare tracked vehicle boxes against the manually marked highway spot check."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from driveforesight.perception import MOTOR_VEHICLES, Detector, Tracker, overlap
from driveforesight.video import VideoReader, probe


def replay(path, width, fps, last_frame):
    cv2.setNumThreads(2)
    detector, tracker = Detector(), Tracker()
    with VideoReader(path, probe(path), width, fps) as reader:
        for index in range(last_frame + 1):
            image = reader.read()
            if image is None:
                raise ValueError(f"Video finished before frame {last_frame}")
            tracks = tracker.step(detector.predict(image), index)
            yield [
                {"label": track.detection.label, "box": track.detection.box.tolist()}
                for track in tracks
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("testing/highway-spot-check.json")
    )
    parser.add_argument("--recorded", type=Path)
    options = parser.parse_args()
    manifest = json.loads(options.manifest.read_text())
    width, height = manifest["resolution"]
    samples = {int(key): boxes for key, boxes in manifest["boxes_pixels"].items()}
    frames = (
        json.loads(options.recorded.read_text())
        if options.recorded
        else replay(
            Path(manifest["source"]), width, manifest["sample_fps"], max(samples)
        )
    )
    report = {}
    for index, tracks in enumerate(frames):
        if index not in samples:
            continue
        expected = np.array(samples[index]) / [width, height, width, height]
        predicted = [
            np.array(item["box"]) for item in tracks if item["label"] in MOTOR_VEHICLES
        ]
        ious = np.zeros((len(expected), len(predicted)))
        for row, target in enumerate(expected):
            for col, box in enumerate(predicted):
                ious[row, col] = overlap(target, box)
        rows, cols = linear_sum_assignment(-(ious >= 0.35).astype(int) - ious * 0.001)
        report[index] = {
            "marked": len(expected),
            "matched": int(np.sum(ious[rows, cols] >= 0.35)),
            "predicted_total": len(predicted),
        }
    print(
        json.dumps(
            {
                "matching_iou": 0.35,
                "frames": report,
                "marked": sum(value["marked"] for value in report.values()),
                "matched": sum(value["matched"] for value in report.values()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
