# DriveForesight replay check

These local checks assess recorded behavior on two dashcam clips. Camera views give approximate relative motion and depth. The impact time and matching boxes were annotated by hand.

- **Cut-in collision.** The first positive flag on the marked target was at 2.4 s. The same vehicle remained flagged at 3.2 s, with an estimated 2–7 m gap. Approximate contact is visible at 3.5–3.6 s, placing the first observed flag 1.1–1.2 s before contact. At 3.4 s, the vehicle was still matched, but its box reached the right edge and the app showed **Cannot tell yet** with no gap estimate. This is a missed update just before impact and limits the value of the warning near contact.
- **Lane change.** No possible-overlap flags appeared in 50 sampled frames. No contact is visible in this excerpt. This checks one ordinary maneuver and cannot establish the false-positive rate.
- **Late-start stress check.** Starting the same collision clip at 3.0 s left three decoded samples before the manually marked contact interval. None produced a possible-overlap alert. This is a missed pre-impact warning when the system has only about half a second of footage.
- **Vehicle detection.** The separate five-frame highway spot check matched 46 of 48 marked vehicle appearances at box IoU ≥0.35. Warning timing is a separate measurement using hand-matched cut-in boxes with IoU ≥0.45.

[Replay measurements](replay-results.json) · [Highway detection annotations](../highway-spot-check.json) · [Warning review screenshot](warning-review.png)

The two clips establish neither real-world accuracy nor the frequency of missed or late warnings. The tracking IDs are local to each run. Contact is a visually marked interval, and the distance figures use monocular camera and vehicle-size assumptions.

## Reproduce

From the project root:

```bash
source .venv/bin/activate
python -m driveforesight.demo testing/dashcam-collision.mp4 --output runtime/polish-collision
python -m driveforesight.demo testing/local-trajectory/lane-change.mp4 --output runtime/trajectory-lane-change
ffmpeg -ss 3 -i testing/dashcam-collision.mp4 -t 2 -an -map_metadata -1 -c:v libx264 -crf 18 runtime/polish-late-start.mp4
python -m driveforesight.demo runtime/polish-late-start.mp4 --output runtime/polish-late-start
python scripts/evaluate_replays.py runtime/polish-collision/frames.jsonl runtime/trajectory-lane-change/frames.jsonl --late-start runtime/polish-late-start/frames.jsonl
python scripts/evaluate_detection.py
```
