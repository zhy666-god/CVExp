"""Train the digit classifier from the official MNIST split."""

import argparse
import hashlib
from pathlib import Path
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import functional as F, InterpolationMode

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "mnist-cnn.pt"


class DigitCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(48 * 7 * 7, 96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 10),
        )


def train(epochs):
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    path = ROOT / ".cache" / "mnist.npz"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
            path,
        )
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    ):
        raise ValueError("Invalid MNIST archive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(path)

    def split(name):
        return TensorDataset(
            torch.from_numpy(data["x_" + name]).unsqueeze(1),
            torch.from_numpy(data["y_" + name]).long(),
        )

    loader = DataLoader(split("train"), batch_size=256, shuffle=True)
    tests = DataLoader(split("test"), batch_size=512)
    model = DigitCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    rng = np.random.default_rng(2026)
    for epoch in range(epochs):
        model.train()
        for x, y in loader:
            x = x.to(device).float() / 255
            x = F.affine(
                x,
                float(rng.uniform(-12, 12)),
                rng.integers(-1, 2, 2).tolist(),
                float(rng.uniform(0.84, 1.13)),
                [float(rng.uniform(-16, 16)), 0.0],
                interpolation=InterpolationMode.BILINEAR,
            )
            if rng.random() < 0.4:
                x = torch.nn.functional.max_pool2d(x, 3, stride=1, padding=1)
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y.to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            correct = sum(
                (model(x.to(device).float() / 255).argmax(1).cpu() == y).sum().item()
                for x, y in tests
            )
        print(f"Epoch {epoch+1}: {correct}/10000", flush=True)
        WEIGHTS.parent.mkdir(exist_ok=True)
        torch.save(
            {"model": model.state_dict(), "correct": correct, "epochs": epoch + 1},
            WEIGHTS,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    train(parser.parse_args().epochs)
