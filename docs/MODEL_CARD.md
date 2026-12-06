# DriveForesightNet model card

## Intended use

Research and simulation. The checkpoint supports pipeline integration experiments and benchmarking on the supplied synthetic generator. Road-safety decisions, vehicle control and metric time-to-contact estimation are outside its intended use.

## Architecture and training

Object features contain position, finite-difference velocity and normalized box dimensions. Spatial self-attention mixes actors at each frame, a positional temporal Transformer encodes twelve observations, and a convolutional encoder adds the current RGB frame. The decoder predicts three smooth paths anchored to the observed position and velocity, along with a categorical distribution for each track. A pooled scene head predicts binary logits for three horizons. Training combines best-mode squared error, mode classification and binary cross-entropy. Predictive mode entropy is available as an uncertainty signal.

The saved CPU checkpoint used eight epochs over 512 synthetic scenes. It was reloaded and evaluated on 128 independently generated scenes with a fixed distinct seed. Synthetic AP was 0.952 and AUROC 0.895. Its minADE of 0.0221 was below the constant-velocity ADE of 0.0320. The forecast is uncalibrated. [Recorded run](../artifacts/smoke-metrics.json).

Trajectories can diverge under occlusion, rapid ego motion, camera geometry changes or detector ID switches. The synthetic-training feature distribution differs from features estimated from camera footage. Camera rate variation can shift effective live horizons. No real-world performance, uncertainty calibration or safety claim follows from the synthetic metrics.

## Upstream checkpoints

- YOLOX-Tiny release 0.1.1rc0 ONNX download. The upstream project is Apache-2.0. The release and COCO recipe identify the checkpoint. A separate checkpoint-specific redistribution grant was not verified, so weights are downloaded from the official release. [YOLOX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0).
- Depth Anything V2 Small at revision recorded in the asset manifest, model card lists Apache-2.0. The output is normalized relative inverse depth. [Checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).
- SegFormer-B0 Cityscapes at the recorded revision. The checkpoint card points to NVIDIA's noncommercial research or evaluation terms. [Checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024), [license](https://github.com/NVlabs/SegFormer/blob/master/LICENSE).
