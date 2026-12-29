"""Optional Modal runner. Only Python source and public MPtrj shards leave the machine."""

import os
from pathlib import Path

import modal

app = modal.App("entalpic-potential")
volume = modal.Volume.from_name(
    os.environ.get("MPTRJ_VOLUME", "entalpic-mptrj"), create_if_missing=True
)
image = (
    modal.Image.from_registry("pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime")
    .pip_install("numpy==2.2.6")
    .add_local_python_source("potential")
)


@app.function(image=image, timeout=180, volumes={"/data": volume})
def check():
    import torch

    return str(torch.__version__), len(list(Path("/data/shards").glob("*.npz")))


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=24576,
    timeout=3600,
    max_containers=1,
    retries=0,
    volumes={"/data": volume},
)
def run(epochs: int, smoke: bool):
    from potential.train import train

    dst = Path("/data/smoke" if smoke else "/data/run")
    train(
        Path("/data/shards"), dst, epochs=epochs, device="cuda", smoke=smoke, commit=volume.commit
    )
    volume.commit()


@app.function(
    image=image,
    gpu="A100",
    cpu=4,
    memory=24576,
    timeout=1200,
    max_containers=1,
    retries=0,
    volumes={"/data": volume},
)
def control(epochs: int):
    from potential.train import train

    train(
        Path("/data/shards"),
        Path("/data/pair"),
        epochs=epochs,
        device="cuda",
        commit=volume.commit,
        pair_only=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(
    epochs: int = 12,
    smoke: bool = False,
    upload: bool = False,
    inspect: bool = False,
    pair_only: bool = False,
    output: str = "",
):
    if upload:
        with volume.batch_upload(force=True) as batch:
            batch.put_directory("data/mptrj/shards", "/shards")
    version, count = check.remote()
    print(f"Torch {version}, {count} shards")
    if inspect:
        return
    if not smoke and count != 182:
        raise ValueError("Incomplete MPtrj upload")
    if pair_only:
        if smoke:
            raise ValueError("Use potential.train for a local control smoke run")
        control.remote(epochs)
        root = "pair"
    else:
        run.remote(epochs, smoke)
        root = "smoke" if smoke else "run"
    out = Path(output) if output else Path("runs/mptrj") / ("" if root == "run" else root)
    out.mkdir(exist_ok=True, parents=True)
    for entry in volume.listdir("/" + root):
        path = Path(entry.path)
        if path.name.startswith("."):
            continue
        with (out / path.name).open("wb") as stream:
            for chunk in volume.read_file(f"/{root}/{path.name}"):
                stream.write(chunk)
