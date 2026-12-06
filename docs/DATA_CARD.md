# Data card

## Used assets

- **Synthetic smoke benchmark.** Mathematical 2D scenes generated with independent seeds 12 and 91. Each episode has twelve observed points per actor at 0.2-second intervals, twelve targets, a rendered scene image, and three collision horizon labels. Collision labels use a pair-distance threshold. Controlled crossing patterns and a simplified motion distribution make these episodes easy to learn relative to traffic on public roads. [Generator](../src/driveforesight/forecast.py).
- **Public development footage.** Street traffic in San Francisco and Golden Gate Bridge at night, both by Editor under CC BY 3.0. Used for qualitative perception checks and throughput. Capture context and visual diversity are limited. No collision annotations were added. [Street traffic and license](https://commons.wikimedia.org/wiki/File:Street_traffic.webm), [bridge traffic and license](https://commons.wikimedia.org/wiki/File:Traffic_on_bridge_at_night.webm).
- **DoTA metadata.** Upstream train and validation JSON were acquired and audited. The schema expects inclusive video endpoints and half-open anomaly spans. One training row fails the consistency checks. Comparing source identifiers across splits finds 177 overlaps. Group by source before sampling training windows. The large video release was left untouched pending research access and terms review. [Audit](../artifacts/dota-audit.json), [upstream release instructions](https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly).

## Pending collections

- Kaggle credentials allowed the Nexar file listing. The official API returned HTTP 403 on the training annotations and indicated competition-rules acceptance may be required. No Nexar assets were downloaded. [Competition data](https://www.kaggle.com/competitions/nexar-collision-prediction/data), [competition rules](https://www.kaggle.com/competitions/nexar-collision-prediction/rules).
- The IDD download page redirects to sign-in and shows the license after sign-in. IDD-3D access and terms still require review. [IDD sign-in](https://idd.insaan.iiit.ac.in/accounts/login/?next=/dataset/download/), [IDD-3D portal](https://idd3d.github.io/).
- CARLA and Waymo trajectories remain pending. The simulator smoke fixtures use independent mathematical tracks. [CARLA](https://github.com/carla-simulator/carla), [Waymo Open Dataset](https://waymo.com/open/).
- DriveForesight-IndiaBench defines scenario and provenance fields. It contains zero footage entries. [Manifest](../data/manifests/DriveForesight-IndiaBench.json).

Uploaded videos are local user data. The application stores originals and analysis metadata for session use. Use the video delete endpoint to remove uploaded originals. Session metadata and exports persist separately.

To repeat the official access check, activate `.venv` and install the optional dataset client with `python -m pip install -e '.[datasets]'`. Run `python -m driveforesight.datasets --nexar-labels`. The command reports a denied download and leaves the existing access restrictions in place.
