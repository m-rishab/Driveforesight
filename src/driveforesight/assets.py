"""Fetch official public development assets and verify published or recorded integrity."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(os.getenv("DF_ASSETS", "data/raw"))
ASSETS = {
    "yolox_tiny.onnx": (
        "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7",
    ),
    "traffic.webm": (
        "https://upload.wikimedia.org/wikipedia/commons/4/4d/Traffic_on_bridge_at_night.webm",
        "d6a77ef780b7de1de06a6ef3fce017e1a9d79ed33170b6209abee5892f85c76d",
    ),
    "street.webm": (
        "https://upload.wikimedia.org/wikipedia/commons/7/70/Street_traffic.webm",
        "e5facb24baf755f0c1193999d823e99f6032661ad2bdef5cc28cc1cbbfde03e2",
    ),
    "dota_train.json": (
        "https://raw.githubusercontent.com/MoonBlvd/Detection-of-Traffic-Anomaly/f8f603b8c06a946bc314752947ed480a4f33f82a/dataset/metadata_train.json",
        "1d8a7a6b90a15992a962a3cdf0c24cec2b88e2add6829581aae604c3f599b5d1",
    ),
    "dota_val.json": (
        "https://raw.githubusercontent.com/MoonBlvd/Detection-of-Traffic-Anomaly/f8f603b8c06a946bc314752947ed480a4f33f82a/dataset/metadata_val.json",
        "306ccc896ef6cc8a7c59ffe6dd668880153a7ee0b055c675f21c544c57748ea4",
    ),
}
SEGMENTER = (
    "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
    "21b3847fae21ddee674abd31129307b6a1235bd9",
)
DEPTH = (
    "depth-anything/Depth-Anything-V2-Small-hf",
    "5426e4f0f36572d16453bbda7a8389317b1bef99",
)
MODEL_HASHES = {
    "segformer": {
        "config.json": "649ba4afbaa11ee730b14ad5e31bd50f2e2d5be661a291e31a91512510dba8d9",
        "preprocessor_config.json": "d96ab2cb112985c19d5ea32f1d1f2369104fc78b1379f5ce26e33ca8646202a7",
        "pytorch_model.bin": "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c",
    },
    "depth": {
        "config.json": "c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75",
        "model.safetensors": "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70",
        "preprocessor_config.json": "d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84",
    },
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def acquire(research_segmentation=False, depth=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (url, checksum) in ASSETS.items():
        target = ROOT / name
        if not target.is_file() or digest(target) != checksum:
            temporary = target.with_suffix(".partial")
            try:
                request = Request(
                    url, headers={"User-Agent": "DriveForesightResearch/0.1"}
                )
                with (
                    urlopen(request, timeout=60) as response,
                    temporary.open("wb") as output,
                ):
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if digest(temporary) != checksum:
                    raise ValueError(f"Unrecognized content for {name}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        manifest[name] = {
            "source": url,
            "sha256": checksum,
            "bytes": target.stat().st_size,
        }
    for enabled, (remote, revision), directory in (
        (research_segmentation, SEGMENTER, "segformer"),
        (depth, DEPTH, "depth"),
    ):
        local = ROOT / directory
        expected = MODEL_HASHES[directory]
        if enabled:
            from huggingface_hub import snapshot_download

            local = Path(
                snapshot_download(
                    remote,
                    revision=revision,
                    local_dir=ROOT / directory,
                    allow_patterns=list(expected),
                )
            )
        if local.is_dir():
            if any(
                not (local / name).is_file() or digest(local / name) != checksum
                for name, checksum in expected.items()
            ):
                raise ValueError(f"Unrecognized model assets in {local}")
            manifest[directory] = {
                "source": f"https://huggingface.co/{remote}",
                "revision": revision,
                "sha256": expected,
            }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-segmentation", action="store_true")
    parser.add_argument("--depth", action="store_true")
    options = parser.parse_args()
    print(json.dumps(acquire(options.research_segmentation, options.depth), indent=2))
