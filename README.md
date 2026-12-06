# DriveForesight

DriveForesight lets you review dashcam footage in a browser. Upload a video or try a sample to see tracked vehicles, rough distance estimates, and possible overlaps in their paths.

## Try the app with Docker

Install Docker Desktop, or Docker Engine with Compose, then run:

```bash
git clone https://github.com/m-rishab/Driveforesight.git
cd Driveforesight

docker compose build
docker compose run --rm driveforesight python -m driveforesight.assets --depth --research-segmentation
docker compose up -d
```

Open the [live Docker app on your computer](http://localhost:8000/?clip=dashcam-collision) and press **Run sample**. The first setup downloads the models and takes a few minutes. The road-coloring model is for noncommercial research. Leave out `--research-segmentation` to skip that view.

If port 8000 is busy, use `DRIVEFORESIGHT_PORT=8001 docker compose up -d` and open [localhost:8001](http://localhost:8001/). Stop the app with `docker compose down`.

## How it works

1. Choose a sample, upload a recording, or open the live camera.
2. **Four views** shows motion arrows, colored road and vehicle regions, relative depth, and the selected vehicle's trail. Choose **Video** to see a single player with optional boxes.
3. Under **Warnings**, click a warning to pause on the saved footage and highlight the same vehicle. Use **Start of lead-up**, **Before warning**, and **At warning** to compare the available frames.
4. Open **More tools** for the top-down view or radar guide. Use **Export** to save the session report.

![Four views showing motion, scene colors, depth and a vehicle trail](testing/local-trajectory/screenshots/follow-traffic-four-views.png)

*Footage by Illegitimate Barrister. [Original video](https://commons.wikimedia.org/wiki/File:Driving_from_Broad_Creek_to_Jennifer_Road_in_Annapolis,_Maryland_(1_June_2026).webm) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The screenshot adds analysis overlays.*

![Paused warning review with the same vehicle highlighted across the views](testing/evaluation/warning-review.png)

*The collision review separates the app's warning from the manually marked impact. [Original footage](https://commons.wikimedia.org/wiki/File:The_van_in_front_suddenly_changed_lanes_and_caused_the_vehicle_to_rear-end_collision.webm), marked public domain on Wikimedia Commons.*

## Run without Docker

From the project folder, use Python 3.14, Node.js 24, and FFmpeg:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip --version
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
npm --prefix frontend ci
python -m driveforesight.assets --depth --research-segmentation
make serve
```

Open [localhost:8000](http://localhost:8000/). Open **Test clip** for the highway, town, collision, and trajectory recordings. The [Testing folder](testing/README.md) has the clips, credits, and tips for checking them.

## What the replay showed

On the collision sample, the app flagged a possible overlap at **2.4 seconds**, about **1.1 seconds** before the manually marked impact. When playback started with only about half a second before impact, the app missed the warning. Distances are rough estimates. Use the app for reviewing footage and research. [Test notes and results](testing/evaluation/README.md).

### Dashcam-trained model

The experimental model uses recent vehicle tracks and the camera image to look for a possible overlap in the next two seconds. After training it, open **Vehicle details** to see its result beside the existing warning.

```bash
source .venv/bin/activate
make train
python scripts/train_dashcam.py
```

For Docker, run `docker compose run --rm driveforesight python -m driveforesight.forecast --device cpu`, then `docker compose run --rm driveforesight python scripts/train_dashcam.py` and restart the app. In the separate test clip, the experimental model missed the cut-in crash. [Training clips and comparison](testing/dashcam-model/README.md).

Run `make lint test build` to check the code after local setup. For more detail, see [Docker setup](docs/DEPLOYMENT.md), [the model card](docs/MODEL_CARD.md), and the [data card](docs/DATA_CARD.md).
