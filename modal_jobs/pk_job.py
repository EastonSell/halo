"""Run one Plato's Key research module (pk.<module>) on a Modal H100, for work too large for the local GPU.

    python -m modal run modal_jobs/pk_job.py --module pk.donor --args "--model Qwen/Qwen3-8B-Base"
    python -m modal run modal_jobs/pk_job.py --module pk.knowledge --args "--model Qwen/Qwen3-8B-Base" --fetch knowledge-qwen3-8b-base

The module runs with --root /mnt/halo/pk-runs, so its outputs land on the Modal Volume "halo-runs"; the job
prints the command that downloads the folder named by --fetch into platos_key/runs/.
"""

import shlex
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent / "platos_key"
OUT = "/mnt/halo/pk-runs"

app = modal.App("pk-job")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==5.20.2", "accelerate")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(ROOT / "pk", "/root/platos_key/pk", ignore=["__pycache__"])
    .add_local_dir(ROOT / "data", "/root/platos_key/data", ignore=["wikidata"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("halo-keys")],
    timeout=3 * 3600,
)
def run(module: str, args: str) -> None:
    cmd = [sys.executable, "-m", module, *shlex.split(args), "--root", OUT]
    try:
        subprocess.run(cmd, cwd="/root/platos_key", check=True)
    finally:
        volume.commit()  # a module that writes as it goes keeps what it finished


@app.local_entrypoint()
def main(module: str, args: str = "", fetch: str = "") -> None:
    run.remote(module, args)
    if fetch:
        print(f"download: python -m modal volume get halo-runs pk-runs/{fetch} platos_key/runs/")
