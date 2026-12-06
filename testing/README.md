# Front-facing dashcam testing clips

Both clips show the road through a vehicle's forward-facing camera. They can be selected in the app or uploaded directly.

- **dashcam-highway.mp4** is a muted, re-encoded 22-second excerpt starting at 00:03 of *Driving from Broad Creek to Jennifer Road in Annapolis, Maryland* by Illegitimate Barrister. The excerpt is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Original clip and credits](https://commons.wikimedia.org/wiki/File:Driving_from_Broad_Creek_to_Jennifer_Road_in_Annapolis,_Maryland_(1_June_2026).webm).
- **dashcam-town.mp4** is a muted, re-encoded 18-second excerpt starting at 00:30 of *On the Road: Driving through Kranj* by Renato Lozinšek. The excerpt is distributed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). [Original clip and credits](https://commons.wikimedia.org/wiki/File:On_the_Road-_Driving_through_Kranj.webm).

The radar guide draws a synthetic sweep and highlights the image positions of detected road users. The footage has no physical radar or radiation measurements.

## Detection spot check

`highway-spot-check.json` marks 48 vehicle appearances on five sampled frames from the Highway dashcam. Reproduce the current result with `python scripts/evaluate_detection.py` from the project root after activating `.venv`. Matching uses one-to-one IoU at 0.35. The annotations cover a selected visible subset and are unsuitable for scoring false-positive rate for the entire clip.

## Collision replay

**dashcam-collision.mp4** is the first nine seconds of a front-facing dashcam recording. A light-colored vehicle cuts in from the right and contact is visible around 3.5–3.6 seconds into this excerpt. The clip was scaled to 960×540, muted and re-encoded. Wikimedia Commons marks the original as public-domain automated footage. [Original clip and provenance](https://commons.wikimedia.org/wiki/File:The_van_in_front_suddenly_changed_lanes_and_caused_the_vehicle_to_rear-end_collision.webm).

Open the **Collision test · cut-in** sample and run it from the start. The impact timestamp is a manual reference. The live **possible overlap** events are computed from frames seen up to that timestamp. In a local Lite-profile run, the cut-in vehicle was flagged at 2.4 s, around one second before the approximate impact. This observation is from a single clip.

## Local trajectory clips

The [local-trajectory folder](local-trajectory/) contains two additional sample videos. The app lists them under **Local trajectory tests**.
