"""Self-contained inference for the SkyGuard OpenSet demo.

Deliberately has no imports from the wider repo so the Space is a standalone
upload. The preprocessing and the two-stage decision below are identical to
live/skyguard_core.py, which live/verify_preprocessing.py asserts is
bit-identical to trained_analyzer.analyse_image_trained.

Decision rule:
  stage 1  cosine distance from the L2-normalised 512-d penultimate feature to
           the class-mean centroid of the argmax-predicted class. Over the
           per-class threshold -> unknown_aerial_object.
  stage 2  softmax confidence and margin, only if stage 1 passes.

Thresholds are the 0.90 quantile of validation distances, frozen. Nothing is
tuned at inference time.
"""

from dataclasses import dataclass
from pathlib import Path
import json

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "normal_sky_model_heldout.pt"
INDEX_PATH = HERE / "feature_index_heldout.pt"
CLASS_NAMES_PATH = HERE / "class_names.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

STATUS_LABEL = {
    "known_normal_object": "KNOWN - normal sky",
    "uncertain_normal_object": "UNCERTAIN",
    "unknown_aerial_object": "UNKNOWN AERIAL OBJECT",
}


@dataclass
class Score:
    label: str
    prob: float
    margin: float
    distance: float
    threshold: float
    status: str
    risk: str
    top3: list

    @property
    def is_flagged(self):
        return self.status == "unknown_aerial_object"

    @property
    def novelty_ratio(self):
        """distance / threshold. Above 1.0 means the distance gate fires."""
        return self.distance / self.threshold if self.threshold else 0.0


class FeatureExtractor(nn.Module):
    def __init__(self, trained_model):
        super().__init__()
        self.features = nn.Sequential(*list(trained_model.children())[:-1])

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


def classify_risk_open_set(prob, margin):
    if prob >= 0.80 and margin >= 0.25:
        return "known_normal_object", "low"
    if prob >= 0.60 and margin >= 0.15:
        return "uncertain_normal_object", "medium"
    return "unknown_aerial_object", "high"


class SkyGuard:
    def __init__(self):
        with open(CLASS_NAMES_PATH) as f:
            self.class_names = json.load(f)

        self.device = torch.device("cpu")
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(self.class_names))
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        self.model = model
        self.feature_model = FeatureExtractor(model).eval()

        index = torch.load(INDEX_PATH, map_location="cpu")
        self.centroids = index["centroids"]
        self.thresholds = index["thresholds"]

    @torch.no_grad()
    def score(self, image: Image.Image) -> Score:
        image = image.convert("RGB")
        tensor = EVAL_TRANSFORM(image).unsqueeze(0)

        probs = torch.softmax(self.model(tensor), dim=1)[0]
        feature = torch.nn.functional.normalize(self.feature_model(tensor), dim=1)[0]

        order = torch.argsort(probs, descending=True)
        best = self.class_names[int(order[0])]
        prob = float(probs[order[0]])
        second = float(probs[order[1]]) if len(order) > 1 else 0.0
        margin = prob - second
        top3 = [(self.class_names[int(i)], float(probs[i])) for i in order[:3]]

        distance = 1.0 - float(feature @ self.centroids[best])
        threshold = float(self.thresholds[best])

        if distance > threshold:
            status, risk = "unknown_aerial_object", "high"
        else:
            status, risk = classify_risk_open_set(prob, margin)

        return Score(label=best, prob=prob, margin=margin, distance=distance,
                     threshold=threshold, status=status, risk=risk, top3=top3)
