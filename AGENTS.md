# AGENTS.md

## Project Overview
Cat vs Dog image classification using ResNet50 transfer learning (PyTorch). Kaggle-style dataset with 25,000 training images and 12,500 test images.

## Directory Layout
```
猫狗识别/              # Main project folder (Chinese name: "Cat and Dog Recognition")
  config.py            # All hyperparameters and paths
  data.py              # Data loading, preprocessing, augmentation (PyTorch Dataset/DataLoader)
  model.py             # ResNet50 transfer learning model definition
  train.py             # Training pipeline with mixed precision, checkpointing
  evaluate.py          # Full metrics: accuracy, precision, recall, F1, confusion matrix, ROC
  predict.py           # Test set prediction + random visualization, generates submission.csv
  demo.py              # Quick demo: predict 10 random test images
  train/train/         # Training images: cat.N.jpg (label=0), dog.N.jpg (label=1)
  test/test1/          # Test images: N.jpg (unlabeled)
  checkpoints/         # Saved models .pth (git-ignored)
  logs/                # Training logs, plots, evaluation report (git-ignored)
  output/              # submission.csv (git-ignored)
```

## Key Commands
```bash
pip install -r requirements.txt
python 猫狗识别/train.py          # Train model, saves best to checkpoints/best_model.pth
python 猫狗识别/evaluate.py       # Evaluate on validation set, generates metrics + plots
python 猫狗识别/predict.py        # Predict test set + visualization, generates output/submission.csv
python 猫狗识别/demo.py           # Quick demo with 10 random test images
```

## Important Details
- **Image labels are in filenames**: `cat.N.jpg` → 0, `dog.N.jpg` → 1
- **Double-nested folders**: data is at `train/train/` and `test/test1/`, not directly under `train/`
- **Model**: ResNet50 frozen base + custom MLP head (512→128→1)
- **Mixed precision training**: AMP with GradScaler for RTX 4070 optimization
- **Checkpoints**: best model saved by val_accuracy; per-epoch checkpoints also saved
- **CosineAnnealingLR**: learning rate schedule from 3e-4 to 1e-6
- **All images resized to 224x224** (ResNet standard input size)
- **RTX 4070 optimizations**: cudnn.benchmark, pin_memory, persistent_workers, prefetch_factor
