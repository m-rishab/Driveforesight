"""Execute all checked-in notebooks with the project kernel."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
destination = root / "runtime/notebooks"
destination.mkdir(parents=True, exist_ok=True)
for path in sorted((root / "notebooks").glob("*.ipynb")):
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=120,
        kernel_name="driveforesight",
        resources={"metadata": {"path": str(root)}},
    ).execute()
    nbformat.write(notebook, destination / path.name)
    print(path.name, flush=True)
