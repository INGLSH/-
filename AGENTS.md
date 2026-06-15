# AGENTS.md

## Project Overview
Cat vs Dog image classification using VGG16 transfer learning (TensorFlow/Keras). Kaggle-style dataset with 25,000 training images and 12,500 test images.

## Directory Layout
```
猫狗识别/              # Main project folder (Chinese name: "Cat and Dog Recognition")
  config.py            # All hyperparameters and paths
  data.py              # Data loading, preprocessing, augmentation
  model.py             # VGG16 transfer learning model definition
  train.py             # Training pipeline with checkpointing
  evaluate.py          # Full metrics: accuracy, precision, recall, F1, confusion matrix, ROC
  predict.py           # Test set prediction, generates submission.csv
  train/train/         # Training images: cat.N.jpg (label=0), dog.N.jpg (label=1)
  test/test1/          # Test images: N.jpg (unlabeled)
  checkpoints/         # Saved models (git-ignored)
  logs/                # Training logs, plots, evaluation report (git-ignored)
  output/              # submission.csv (git-ignored)
```

## Key Commands
```bash
pip install -r requirements.txt
python 猫狗识别/train.py          # Train model, saves best to checkpoints/best_model.h5
python 猫狗识别/evaluate.py       # Evaluate on validation set, generates metrics + plots
python 猫狗识别/predict.py        # Predict test set, generates output/submission.csv
```

## Important Details
- **Image labels are in filenames**: `cat.N.jpg` → 0, `dog.N.jpg` → 1
- **Double-nested folders**: data is at `train/train/` and `test/test1/`, not directly under `train/`
- **Model**: VGG16 frozen base + custom head (GlobalAvgPool → Dense 256 → Dropout → Sigmoid)
- **Checkpoints**: best model saved by `val_accuracy`; per-epoch checkpoints also saved
- **EarlyStopping**: patience=5, restores best weights
- **All images resized to 150x150** during preprocessing
