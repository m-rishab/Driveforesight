"""FFmpeg-backed video sampling with a uniform model time base."""

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    duration: float


def probe(path: Path) -> VideoInfo:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:stream_side_data=rotation:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=15,
    )
    metadata = json.loads(result.stdout)
    stream = metadata["streams"][0]
    width, height = stream["width"], stream["height"]
    if any(
        abs(item.get("rotation", 0)) == 90 for item in stream.get("side_data_list", [])
    ):
        width, height = height, width
    duration = float(metadata["format"]["duration"])
    if not (0 < width <= 3840 and 0 < height <= 3840 and width * height <= 3840 * 2160):
        raise ValueError("Video exceeds the supported resolution")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration is invalid")
    return VideoInfo(width, height, duration)


class VideoReader:
    def __init__(self, path, info, width, fps, start=0.0):
        self.width = min(width, info.width)
        self.height = max(2, round(info.height * self.width / info.width / 2) * 2)
        self.command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(path),
            "-an",
            "-sn",
            "-vf",
            f"fps={fps},scale={self.width}:{self.height}",
            "-pix_fmt",
            "bgr24",
            "-c:v",
            "rawvideo",
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return self

    def read(self):
        size = self.width * self.height * 3
        payload = self.process.stdout.read(size)
        if not payload:
            if self.process.wait(timeout=5):
                raise ValueError("Video decode failed")
            return None
        if len(payload) != size:
            raise ValueError("Video decoder returned a partial frame")
        return np.frombuffer(payload, dtype=np.uint8).reshape(
            self.height, self.width, 3
        )

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
