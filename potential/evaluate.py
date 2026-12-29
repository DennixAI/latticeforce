"""Rescore a saved potential on the test partition without loading the training graphs."""

import argparse
import json
from pathlib import Path

import torch

from .calculator import DEFAULT, CrystalCalculator
from .dataset import Dataset
from .train import evaluate


def rescore(shards, checkpoint, device):
    torch.set_num_threads(5)
    model = CrystalCalculator(checkpoint).model.float().to(device)
    data = Dataset(shards, device, test_only=True)
    test = data.splits[2]
    print(f"Scoring {len(test):,} frames from {shards}", flush=True)
    metrics = evaluate(model, data, test)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, default=Path("data/mptrj/shards"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    rescore(args.shards, args.checkpoint, args.device)
