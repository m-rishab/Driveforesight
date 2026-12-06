"""Experimental per-vehicle overlap model trained on real dashcam tracks."""

from pathlib import Path

import cv2
import torch
from torch import nn

from .forecast import CONTEXT, DriveForesightNet

OVERLAP_CHECKPOINT = Path("artifacts/driveforesight-dashcam.pt")
OVERLAP_HORIZON = 2.0
OVERLAP_THRESHOLD = 0.5
MIN_OBSERVATIONS = 4
MAX_ACTORS = 24


class DashcamOverlapNet(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else DriveForesightNet()
        self.overlap = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, tracks, observed, images):
        actors = self.backbone.encode_actors(tracks, observed, images)
        return self.overlap(actors).squeeze(-1)


def input_tracks(tracks, frame_index, rgb, max_actors=MAX_ACTORS):
    """Pack each track by observed frame index, never by a later detection."""
    ordered = sorted(
        tracks,
        key=lambda track: (len(track.history), track.detection.score),
        reverse=True,
    )[:max_actors]
    inputs = torch.zeros(CONTEXT, max_actors, 6)
    observed = torch.zeros(CONTEXT, max_actors, dtype=torch.bool)
    for actor, track in enumerate(ordered):
        for index, features in track.history:
            offset = index - frame_index + CONTEXT - 1
            if 0 <= offset < CONTEXT:
                inputs[offset, actor] = torch.from_numpy(features)
                observed[offset, actor] = True
    image = torch.from_numpy(cv2.resize(rgb, (48, 48))).permute(2, 0, 1).float() / 255
    return ordered, inputs, observed, image


def score_tracks(model, tracks, frame_index, rgb):
    ordered, inputs, observed, image = input_tracks(tracks, frame_index, rgb)
    eligible = observed.sum(dim=0) >= MIN_OBSERVATIONS
    if not eligible.any():
        return {}
    with torch.inference_mode():
        scores = model(inputs[None], observed[None], image[None])[0].sigmoid()
    return {
        track.id: float(scores[index])
        for index, track in enumerate(ordered)
        if eligible[index]
    }


def load_overlap(path=OVERLAP_CHECKPOINT):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload.get("kind") != "real_dashcam_overlap_pilot"
        or payload.get("version") != 1
    ):
        raise ValueError("Unsupported dashcam overlap checkpoint")
    model = DashcamOverlapNet()
    model.load_state_dict(payload["state"])
    return model.eval()
