# Running with Docker

Docker runs the website and its Python service together. Install Docker with Compose, then run these commands from the project folder:

```bash
docker compose build
docker compose run --rm driveforesight python -m driveforesight.assets --depth --research-segmentation
docker compose up -d
```

Open [localhost:8000](http://localhost:8000/). The setup command downloads the models once into a Docker volume. The road-coloring model can be used for noncommercial research. Omit `--research-segmentation` to run without it.

If port 8000 is in use:

```bash
DRIVEFORESIGHT_PORT=8001 docker compose up -d
```

Open [localhost:8001](http://localhost:8001/). Read logs with `docker compose logs -f driveforesight` and stop with `docker compose down`. Models, uploaded files and session history remain in their Docker volumes after this command.

### Optional training demo

To fill the optional **Model path** view with predictions from the small simulation training exercise:

```bash
docker compose run --rm driveforesight python -m driveforesight.forecast --device cpu
docker compose restart driveforesight
```

The warning review and four views work without this step. The Docker app binds to your own computer. For a public deployment, add sign-in, HTTPS and limits for uploads before exposing it to the internet.
