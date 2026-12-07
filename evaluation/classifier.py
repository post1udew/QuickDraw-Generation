import numpy as np
import torch
from torch import nn

from common import CLASSES
from runtime import normalize


class SketchClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for source, target in ((1, 32), (32, 64), (64, 128)):
            layers.extend((
                nn.Conv2d(source, target, 3, padding=1),
                nn.BatchNorm2d(target),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ))
        self.layers = nn.Sequential(*layers)
        self.features = nn.Sequential(nn.Flatten(), nn.Linear(128 * 3 * 3, 128), nn.ReLU())
        self.head = nn.Linear(128, len(CLASSES))

    def forward(self, images, return_features=False):
        features = self.features(self.layers(images))
        logits = self.head(features)
        return (logits, features) if return_features else logits


def load_classifier(path, device, dataset):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != 1 or state["metadata"]["dataset_sha256"] != dataset.fingerprint:
        raise ValueError(f"{path} does not match the current QuickDraw split")
    model = SketchClassifier()
    model.load_state_dict(state["model"])
    return model.eval().to(device), state["metadata"]


@torch.inference_mode()
def extract(model, bitmaps, device, size):
    vectors, predictions = [], []
    for batch in torch.from_numpy(bitmaps).split(size):
        logits, features = model(normalize(batch).to(device), return_features=True)
        vectors.append(features)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return torch.cat(vectors), np.concatenate(predictions)
