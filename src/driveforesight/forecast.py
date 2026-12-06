"""Spatiotemporal forecasting and a reproducible synthetic smoke experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

CONTEXT = 12
STEPS = 12
MODES = 3
DT = 0.2


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DriveForesightNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.objects = nn.Linear(6, width)
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.interactions = nn.MultiheadAttention(width, 4, batch_first=True)
        self.position = nn.Parameter(torch.zeros(CONTEXT, width))
        layer = nn.TransformerEncoderLayer(
            width, 4, 2 * width, dropout=0.1, batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.paths = nn.Linear(width, MODES * 2 * 2)
        nn.init.normal_(self.paths.weight, std=0.005)
        nn.init.zeros_(self.paths.bias)
        self.register_buffer(
            "forecast_time", DT * torch.arange(1, STEPS + 1), persistent=False
        )
        self.mode_scores = nn.Linear(width, MODES)
        self.collision = nn.Linear(width, 3)

    def encode_actors(self, tracks, observed, image, *, vision=True, interactions=True):
        batch, time, actors, _ = tracks.shape
        frame = self.objects(tracks).reshape(batch * time, actors, -1)
        padding = ~observed.reshape(batch * time, actors)
        padding = padding & ~padding.all(dim=1, keepdim=True)
        if interactions:
            attended, _ = self.interactions(
                frame, frame, frame, key_padding_mask=padding, need_weights=False
            )
            frame = frame + attended
        fused = frame.reshape(batch, time, actors, -1)
        fused = fused * observed.unsqueeze(-1)
        sequence = fused.transpose(1, 2) + self.position[:time]
        encoded = self.temporal(sequence.reshape(batch * actors, time, -1))[:, -1]
        encoded = encoded.reshape(batch, actors, -1)
        if vision:
            encoded = encoded + self.vision(image)[:, None]
        return encoded

    def forward(self, tracks, observed, image, *, vision=True, interactions=True):
        encoded = self.encode_actors(
            tracks, observed, image, vision=vision, interactions=interactions
        )
        batch, actors, _ = encoded.shape
        coefficients = self.paths(encoded).reshape(batch, actors, MODES, 2, 2)
        time = self.forecast_time[None, None, None, :, None]
        current = tracks[:, -1, :, None, None, :2]
        velocity = tracks[:, -1, :, None, None, 2:4]
        acceleration = 0.15 * coefficients[..., :1, :].tanh()
        jerk = 0.06 * coefficients[..., 1:, :].tanh()
        paths = (
            current
            + velocity * time
            + acceleration * (time**2 / 2)
            + jerk * (time**3 / 6)
        )
        present = observed[:, -1, :, None]
        pooled = (encoded * present).sum(1) / present.sum(1).clamp_min(1)
        return paths, self.mode_scores(encoded), self.collision(pooled)


def synthetic(seed, count, actors=4):
    """Generate disjoint simulator episodes in a unitless plane."""
    rng = np.random.default_rng(seed)
    time = np.arange(1 - CONTEXT, STEPS + 1, dtype=np.float32) * DT
    points = np.empty((count, time.size, actors, 2), dtype=np.float32)
    frames = np.zeros((count, 3, 48, 48), dtype=np.float32)
    frames[:, :, :, 10:38] = 0.16
    frames[:, :, ::6, 23:25] = 0.65
    for scene in range(count):
        origin = rng.uniform(-0.5, 0.5, (actors, 2))
        velocity = rng.uniform(-0.23, 0.23, (actors, 2))
        acceleration = rng.uniform(-0.045, 0.045, (actors, 2))
        if scene % 2 == 0:
            arrival = rng.uniform(0.55, 2.4)
            origin[:2] = [[-0.27, 0.0], [0.0, -0.26]]
            velocity[:2] = -origin[:2] / arrival
            acceleration[:2] = 0
        points[scene] = (
            origin
            + time[:, None, None] * velocity
            + 0.5 * time[:, None, None] ** 2 * acceleration
        )
        for x, y in ((origin + 0.8) * 29).astype(int).clip(1, 46):
            frames[scene, :, y - 1 : y + 2, x - 1 : x + 2] = 1
    history = points[:, :CONTEXT]
    velocity = np.diff(history, axis=1, prepend=history[:, :1]) / DT
    size = np.full_like(history, 0.06)
    target = points[:, CONTEXT:].transpose(0, 2, 1, 3)
    separations = np.linalg.norm(target[:, :, None] - target[:, None, :], axis=-1)
    diagonal = np.arange(actors)
    separations[:, diagonal, diagonal] = np.inf
    collision = separations.min(axis=(1, 2)) < 0.07
    horizons = np.stack([collision[:, :h].any(axis=1) for h in (4, 8, 12)], axis=1)
    return tuple(
        map(
            torch.from_numpy,
            (
                np.concatenate((history, velocity, size), axis=-1),
                np.ones(history.shape[:-1], dtype=bool),
                frames,
                target.copy(),
                horizons.astype(np.float32),
            ),
        )
    )


def objective(predictions, target, collision):
    paths, modes, risk = predictions
    errors = (paths - target[:, :, None]).square().mean(dim=(-1, -2))
    best_error, best_mode = errors.min(dim=-1)
    return (
        8 * best_error.mean()
        + 0.12 * F.cross_entropy(modes.flatten(0, 1), best_mode.flatten())
        + F.binary_cross_entropy_with_logits(risk, collision)
    )


def evaluate(model, split, target_device, **options):
    tracks, observed, images, target, labels = [
        item.to(target_device) for item in split
    ]
    model.eval()
    with torch.inference_mode():
        paths, _, logits = model(tracks, observed, images, **options)
        distance = (paths - target[:, :, None]).norm(dim=-1)
        baseline = tracks[:, -1, :, None, :2] + tracks[:, -1, :, None, 2:4] * (
            torch.arange(1, STEPS + 1, device=target_device)[None, :, None] * DT
        )
        baseline_distance = (baseline - target).norm(dim=-1)
        scores = logits.sigmoid()[:, -1].cpu().numpy()
        truth = labels[:, -1].cpu().numpy()
        return {
            "minADE": distance.mean(-1).min(-1).values.mean().item(),
            "minFDE": distance[..., -1].min(-1).values.mean().item(),
            "constant_velocity_ADE": baseline_distance.mean().item(),
            "constant_velocity_FDE": baseline_distance[..., -1].mean().item(),
            "average_precision": float(average_precision_score(truth, scores)),
            "auroc": float(roc_auc_score(truth, scores)),
            "brier": float(np.mean((scores - truth) ** 2)),
        }


def train(output, epochs=8, count=512, accelerator="auto"):
    if epochs < 1 or count < 2:
        raise ValueError("Training requires at least one epoch and two scenes")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(12)
    torch.set_num_threads(4)
    target_device = device() if accelerator == "auto" else torch.device(accelerator)
    model = DriveForesightNet().to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    batches = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(*synthetic(12, count)),
        batch_size=32,
        shuffle=True,
    )
    losses = []
    for _ in range(epochs):
        model.train()
        running = 0.0
        for tracks, observed, images, target, risk in batches:
            tracks, observed, images, target, risk = (
                tensor.to(target_device)
                for tensor in (tracks, observed, images, target, risk)
            )
            loss = objective(model(tracks, observed, images), target, risk)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            running += loss.item() * len(tracks)
        losses.append(running / count)
    checkpoint = output / "driveforesight-smoke.pt"
    torch.save(
        {"state": model.state_dict(), "kind": "synthetic_smoke", "version": 2},
        checkpoint,
    )
    restored = DriveForesightNet().to(target_device)
    restored.load_state_dict(torch.load(checkpoint, weights_only=True)["state"])
    metrics = {
        "provenance": "mathematical simulation",
        "device": str(target_device),
        "train_seed": 12,
        "evaluation_seed": 91,
        "train_scenes": count,
        "evaluation_scenes": 128,
        "loss": losses,
        **evaluate(restored, synthetic(91, 128), target_device),
    }
    (output / "smoke-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--scenes", type=int, default=512)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
    )
    args = parser.parse_args()
    print(
        json.dumps(train(args.output, args.epochs, args.scenes, args.device), indent=2)
    )
