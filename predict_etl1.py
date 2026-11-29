#!/usr/bin/env python3
"""Predict one ETL1 character image using a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import transforms


class CharacterCNN(nn.Module):
    def __init__(self, number_of_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, number_of_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    index_to_class = checkpoint["index_to_class"]
    image_size = int(checkpoint.get("image_size", 64))

    model = CharacterCNN(len(index_to_class)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    with Image.open(args.image) as image:
        image = ImageOps.invert(image.convert("L"))
        tensor = transform(image.convert("L")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = model(tensor).softmax(dim=1)[0]
        top_k = min(args.top_k, probabilities.numel())
        scores, indices = probabilities.topk(top_k)

    for rank, (score, index) in enumerate(
        zip(scores.tolist(), indices.tolist()), start=1
    ):
        label = index_to_class[str(index)]
        print(f"{rank}. {label!r}: {score:.2%}")


if __name__ == "__main__":
    main()