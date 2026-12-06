"""Audit local datasets without reading or returning credential contents."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from .assets import ROOT


class Anomaly(BaseModel):
    video_start: int = Field(ge=0)
    video_end: int = Field(ge=0)
    anomaly_start: int
    anomaly_end: int
    anomaly_class: str
    num_frames: int = Field(gt=0)
    subset: str

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.video_end - self.video_start + 1 != self.num_frames:
            raise ValueError("Frame count differs from inclusive clip bounds")
        if not 0 <= self.anomaly_start < self.anomaly_end <= self.num_frames:
            raise ValueError("Anomaly interval falls outside the clip")
        return self


def kaggle_credentials_present():
    base = Path(os.getenv("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return bool(
        os.getenv("KAGGLE_API_TOKEN")
        or (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
        or (base / "kaggle.json").is_file()
        or (base / "access_token").is_file()
    )


def audit_dota(root=ROOT):
    distributions = {}
    source_ids = {}
    for split in ("train", "val"):
        entries = json.loads((root / f"dota_{split}.json").read_text())
        classes = Counter()
        invalid = []
        for video, row in entries.items():
            try:
                annotation = Anomaly.model_validate(row)
                if annotation.subset != split:
                    raise ValueError("Split does not match upstream file")
                classes[annotation.anomaly_class] += 1
            except ValueError:
                invalid.append(video)
        distributions[split] = {
            "clips": len(entries),
            "classes": dict(classes),
            "invalid": invalid,
        }
        source_ids[split] = {video.rsplit("_", 1)[0] for video in entries}
    return {
        "splits": distributions,
        "cross_split_source_ids": sorted(source_ids["train"] & source_ids["val"]),
    }


def download_nexar_labels(root=ROOT):
    if not kaggle_credentials_present():
        raise RuntimeError(
            "Configure Kaggle credentials in the project environment first"
        )
    destination = root / "nexar"
    destination.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "kaggle",
            "competitions",
            "download",
            "-c",
            "nexar-collision-prediction",
            "-f",
            "train.csv",
            "-p",
            str(destination),
            "-q",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed.returncode:
        if "403" in completed.stderr or "403" in completed.stdout:
            raise RuntimeError(
                "Kaggle denied training annotations (HTTP 403). Review the competition rules "
                "at https://www.kaggle.com/competitions/nexar-collision-prediction/rules"
            )
        raise RuntimeError("Kaggle could not download training annotations")
    return sorted(str(path) for path in destination.glob("train.csv*"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nexar-labels", action="store_true")
    args = parser.parse_args()
    if args.nexar_labels:
        try:
            print(json.dumps({"downloads": download_nexar_labels()}))
        except (RuntimeError, FileNotFoundError, subprocess.TimeoutExpired) as error:
            parser.exit(1, f"{error}\n")
    else:
        print(
            json.dumps(
                {
                    "kaggle_credentials_present": kaggle_credentials_present(),
                    **audit_dota(),
                },
                indent=2,
            )
        )
