# Pneumonia Chest X-ray Classification — Deep Learning for Medical Imaging

Binary classification of chest X-rays (NORMAL vs PNEUMONIA) using VGG16
transfer learning — built and evaluated the way a clinical screening tool
should be: sensitivity-first.

## Approach

- **EDA on the images themselves** — class imbalance, pixel-intensity
  distributions by class, resolution analysis, with documented decisions
- **VGG16 transfer learning** with a custom classification head; augmentation
  tuned for X-rays (horizontal flip disabled — chest orientation matters)
- **Threshold analysis instead of default 0.5** — a full
  sensitivity/specificity/precision table across thresholds, because in
  screening, a missed pneumonia (false negative) is the costly error
- Confusion-matrix reading framed in clinical terms (missed cases vs false
  alarms), plus a ready `predict_xray()` inference function with a tuned
  decision threshold

## Result

**91.83% accuracy** with the operating threshold chosen to minimize missed
pneumonia cases at acceptable false-alarm cost.

## Contents

| File | Description |
|---|---|
| `pneumonia_xray_classification.ipynb` | Full notebook with rendered outputs (image EDA, training curves, threshold table, confusion matrix) |

> Dataset: public anonymized chest X-ray dataset (Kaggle); loading steps in
> the notebook. Images not committed.

## Tools

Python · TensorFlow/Keras · VGG16 (transfer learning) · scikit-learn · matplotlib
