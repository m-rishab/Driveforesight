# Dashcam overlap experiment

The model takes the camera image and recent tracked vehicle positions and sizes. For each tracked motor vehicle with enough history, it gives a score for contact within two seconds. The score is experimental and has no probability calibration. Training and evaluation used the default Lite profile at five frames per second. The existing motion rule still controls the warning timeline.

## Clips

- Training used a truck rear-end collision, steady following traffic, and a highway lane change.
- Testing used a different recording of a van cutting in before impact, and a town drive with no impact.

The [clip manifest](clips.json) records the split, impact time ranges, and manually marked boxes around the vehicles that made contact. The truck source is marked public domain on Wikimedia Commons. Training downloads and checks the original file and takes a 7.2-second excerpt starting at 15 seconds. [Original truck footage](https://commons.wikimedia.org/wiki/File:The_speeding_car_rear-ended_into_the_truck_in_front,_and_the_front_hood_was_blown_open.webm).

## Run

Set up the project and detector first using the [main README](../../README.md). From the project root, run:

```bash
source .venv/bin/activate
make train
python scripts/train_dashcam.py
```

Restart the app and open **Vehicle details**. The script saves the weights and report under `artifacts/`. Use `--scratch` to train without the synthetic starting weights. The saved report records the initialization used.

## Held-out results

- **Van cut-in:** the model missed the impact at its fixed score threshold of 0.5. The existing rule first flagged the van at 2.4 seconds, 1.1 seconds before the earliest marked contact.
- **Town driving:** the model flagged 0 of 72 evaluated frames. The existing rule flagged 4 of 72.

Training had 10 positive vehicle frames from one impact. Testing had 7 positive vehicle frames from one different impact. Nearby frames from the same recording are related, so these counts provide little evidence about how the model will do on other roads or crashes. [Full run report](../../artifacts/driveforesight-dashcam.json).
