# Micro-Doppler Based Target Classification — Drone vs Bird

**Smart India Hackathon 2024 | Problem Statement SIH1606**  
**Team: ASTRODRONES_BITS | Team ID: 32948**

---

## Overview

This project implements a **Convolutional Neural Network (CNN)** trained on **micro-Doppler spectrograms** from Continuous Wave (CW) radar data to classify aerial targets as **drones** or **birds** in real time.

Drone rotors produce unique periodic micro-Doppler signatures that differ significantly from the flapping-wing signatures of birds. We exploit these differences by converting radar IQ data into time-frequency spectrograms and classifying them with a deep CNN.

```
Data Collection → Spectrogram Generation → CNN Training → Real-Time Prediction
```

---

## Project Structure

```
microdoppler-cnn/
├── data/
│   ├── raw/                        # Raw radar IQ / CSV files
│   └── spectrograms/
│       ├── train/
│       │   ├── drone/              # Drone spectrogram images
│       │   └── bird/               # Bird spectrogram images
│       ├── val/
│       │   ├── drone/
│       │   └── bird/
│       └── test/
│           ├── drone/
│           └── bird/
├── models/
│   ├── cnn_model.py                # CNN architecture (PyTorch)
│   └── checkpoints/                # Saved model weights (.pth)
├── utils/
│   ├── dataset.py                  # Custom Dataset & DataLoader
│   ├── spectrogram.py              # Raw radar → spectrogram conversion
│   ├── augmentation.py             # Data augmentation transforms
│   └── metrics.py                  # Accuracy, F1, confusion matrix
├── notebooks/
│   └── EDA_and_Visualisation.ipynb # Exploratory data analysis
├── results/
│   └── plots/                      # Training curves, confusion matrices
├── train.py                        # Training script
├── evaluate.py                     # Evaluation / test-set metrics
├── predict.py                      # Single-image inference
├── requirements.txt
└── README.md
```

---

## CNN Architecture

| Layer        | Config                              |
|--------------|-------------------------------------|
| Conv2d + BN  | 3→32, kernel 5×5, stride 1          |
| MaxPool2d    | 2×2                                 |
| Dropout      | 25 %                                |
| Conv2d + BN  | 32→64, kernel 3×3, stride 1         |
| MaxPool2d    | 2×2                                 |
| Dropout      | 25 %                                |
| Conv2d + BN  | 64→128, kernel 3×3, stride 1        |
| MaxPool2d    | 2×2                                 |
| Dropout      | 25 %                                |
| Flatten      | —                                   |
| Linear       | adaptive → 512                      |
| ReLU + Drop  | 50 %                                |
| Linear       | 512 → 2 (Drone / Bird)              |
| Softmax      | output probabilities                |

---

## Setup

```bash
git clone https://github.com/<your-username>/microdoppler-cnn.git
cd microdoppler-cnn
pip install -r requirements.txt
```

---

## Dataset

We use the **DIAT-µSAT Micro-Doppler Signature Dataset** (IEEE DataPort):  
https://ieee-dataport.org/documents/diat-msat-micro-doppler-signature-dataset-small-unmanned-aerial-vehicle-suav

Place raw files under `data/raw/`, then generate spectrograms:

```bash
python utils/spectrogram.py --input data/raw/ --output data/spectrograms/
```

---

## Training

```bash
python train.py \
  --data_dir data/spectrograms \
  --epochs 50 \
  --batch_size 32 \
  --lr 1e-3 \
  --img_size 128 \
  --save_dir models/checkpoints
```

Key flags:

| Flag           | Default | Description                     |
|----------------|---------|---------------------------------|
| `--epochs`     | 50      | Training epochs                 |
| `--batch_size` | 32      | Batch size                      |
| `--lr`         | 1e-3    | Learning rate                   |
| `--img_size`   | 128     | Resize spectrograms to N×N      |
| `--dropout`    | 0.25    | Dropout rate (conv layers)      |
| `--augment`    | True    | Enable data augmentation        |

---

## Evaluation

```bash
python evaluate.py \
  --data_dir data/spectrograms/test \
  --checkpoint models/checkpoints/best_model.pth
```

Outputs: Accuracy, Precision, Recall, F1-Score, Confusion Matrix (saved to `results/plots/`).

---

## Single-Image Prediction

```bash
python predict.py --image path/to/spectrogram.jpg --checkpoint models/checkpoints/best_model.pth
```

Output example:
```
Prediction : DRONE
Drone Prob : 0.9731
Bird  Prob : 0.0269
```

---

## Results (Example — retrain on your dataset)

| Metric    | Value  |
|-----------|--------|
| Accuracy  | ~94 %  |
| Precision | ~93 %  |
| Recall    | ~95 %  |
| F1-Score  | ~94 %  |

---

## Tech Stack

- **Python 3.9+**
- **PyTorch 2.x** — model training
- **torchvision** — transforms & datasets
- **NumPy / SciPy** — signal processing
- **Matplotlib / Seaborn** — visualisation
- **scikit-learn** — metrics
- **Pillow** — image I/O

---

## Contributors

The project was done the following people - Mantra Mehta, Manthan Kashyap Datta, Gautam Singhvie, Neerav Krishna, Neeharika Maram, Darshil Chauhan.

---

## References

1. DIAT-µSAT Dataset — https://ieee-dataport.org/documents/diat-%C2%B5sat-microdoppler-signature-dataset-small-unmanned-aerial-vehicle-suav
2. IBM — Convolutional Neural Networks — https://www.ibm.com/topics/convolutional-neural-networks
3. What is a Spectrogram — https://vibrationresearch.com/blog/what-is-a-spectrogram/
4. GMTI Literature — https://microsite.geo.uzh.ch/rsldocuments/research/SARlab/GMTILiterature/Ver09/PDF/CLHW06.pdf

---

## License

MIT License — free to use, modify, and distribute with attribution.
