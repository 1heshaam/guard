# SkyGuard OpenSet

Drone detection by **novelty rejection**. The model is trained only on normal
sky categories — aircraft, birds, helicopters, cloud/empty sky, and blur
artefacts — and has never seen a drone. Anything that does not match the
learned normal sky is flagged as an unknown aerial object.

Upload an image or a short video clip.

## How the decision is made

Frozen ImageNet ResNet-18 backbone with a trained linear probe. Novelty is
decided in two stages:

1. **Distance gate** — cosine distance from the L2-normalised 512-d penultimate
   feature to the class-mean centroid of the predicted class. Per-class
   thresholds are the 0.90 quantile of validation distances.
2. **Confidence stage** — softmax confidence and margin, applied only if the
   distance gate passes.

No distribution is fitted; there is no covariance estimate. This is
nearest-class-mean cosine distance with a quantile-calibrated threshold.

## Measured performance

Held-out test set (388 known images) and an out-of-distribution set (787 drone
images), scored once with frozen thresholds.

| metric | value |
|---|---|
| Accuracy on known classes | 94.85% |
| Drone detection rate (TPR) | 72.3% |
| False-positive rate on known sky | 17.0% |
| Open-set AUC | 0.837 |

## Limitations

- **17% of ordinary sky images are flagged.** False alarms are frequent.
- **27.7% of drones are missed**; over half are absorbed by the `helicopter`
  class, which shares rotorcraft geometry with quadcopters.
- The model classifies the **whole frame** and is globally average-pooled, so a
  small object in a large frame barely shifts the score. Close-cropped images
  work considerably better.
- Trained on ~1,900 images across 5 classes, so the decision boundary is soft.
- Drone evaluation images are web photographs, a different domain from any live
  camera setup.
