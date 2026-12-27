# Cardiomegaly Detection from Chest X-Rays

Detecting cardiomegaly (an enlarged heart) from chest X-rays with a DenseNet-121 model.
Project for the course CIT651 Statistical Analysis and Machine Learning.

**Status:** the data preprocessing and training code are finished. The full training run and the evaluation on the test data are not done yet.

## Files

| File | Purpose |
|---|---|
| `Preprocessing.py` | Functions to read, augment and normalize one X-ray |
| `DataGenerator2D.py` | Loads one split (train, val or test) and gives batches ready for DenseNet-121 |
| `data preprocessing.ipynb` | Loads the three splits, checks one batch and shows sample images |
| `Models.py` | DenseNet-121 pretrained on ImageNet, with one output for cardiomegaly |
| `Evaluation_matrices.py` | AUC, F1, sensitivity and specificity |
| `Training.py` | Training loop, evaluation, saving the best weights and early stopping |
| `cardiomegaly training_DenseNet121.ipynb` | Trains the model and plots the results of each epoch |

## Dataset

The images are a subset of the public NIH ChestX-ray14 dataset: 8,328 grayscale PNG images of 512 x 512 from 5,675 patients.

| Split | Cardiomegaly | Normal | Total | Patients |
|---|---|---|---|---|
| train | 1,945 | 3,913 | 5,858 | 3,972 |
| val | 376 | 826 | 1,202 | 851 |
| test | 455 | 813 | 1,268 | 852 |

- **Cardiomegaly:** the X-ray findings include cardiomegaly, alone or with other diseases.
- **Normal:** the X-ray is labeled "No Finding".
- No patient appears in more than one split.
- All images can be read, there are no identical files, and the folders match `labels.csv`.

The dataset is not in this repository because of its size. Put it next to the code like this:

```
├── train
│   ├── cardiomegaly
│   └── normal
├── val
│   ├── cardiomegaly
│   └── normal
├── test
│   ├── cardiomegaly
│   └── normal
├── labels.csv
├── Preprocessing.py
├── DataGenerator2D.py
└── data preprocessing.ipynb
```

The code takes the labels from the folder names. `labels.csv` holds the extra details of each image, such as patient ID, age, view position and all findings.

## Preprocessing steps

1. Read the X-ray as a grayscale image.
2. Resize it to 224 x 224.
3. Augment it (training images only):
   - rotation up to ±7 degrees
   - shift up to ±5% of the image size
   - zoom up to ±5%
   - contrast and brightness up to ±10%
4. Scale the pixels to 0-1 and repeat the image on 3 channels.
5. Normalize with the ImageNet mean and std, as the pretrained DenseNet-121 expects.

Horizontal flip is not used, because it would move the heart to the wrong side of the chest.

## Installation

Tested with Python 3.11, PyTorch 2.9.1 and torchvision 0.24.1 (CUDA 12.8), OpenCV 4.11, NumPy 1.26, scikit-learn 1.8 and Matplotlib 3.10.

```
git clone -b densenet-training https://github.com/mohamedtarek10/Cardiomegaly-Detection-from-Chest-X-Rays.git
pip install torch torchvision opencv-python numpy scikit-learn matplotlib notebook
```

To use an NVIDIA GPU, install the CUDA version of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

## Usage

Open `data preprocessing.ipynb` and run all cells, or use the generator in your own code:

```python
from DataGenerator2D import DataGenerator2D

train_data = DataGenerator2D('train', img_size=224, augment=True)
val_data = DataGenerator2D('val', img_size=224)

train_generator = train_data.get_loader(batch_size=32, shuffle=True)
val_generator = val_data.get_loader(batch_size=32)

X, y = next(iter(train_generator))
print(X.shape)  # torch.Size([32, 3, 224, 224])
print(y.shape)  # torch.Size([32, 1]), 0 = normal, 1 = cardiomegaly
```

`get_loader` also takes `num_workers` to load the images in parallel. In a Python script on Windows, put the code under `if __name__ == '__main__':` when `num_workers` is more than 0.

### Class imbalance

There are about twice as many normal images as cardiomegaly images. `positive_weight()` returns the ratio (2.01 for the training data), which can be given to the loss:

```python
import torch

loss = torch.nn.BCEWithLogitsLoss(pos_weight=train_data.positive_weight())
```

## Training

Open `cardiomegaly training_DenseNet121.ipynb` and run all cells. The settings are:

| Setting | Value |
|---|---|
| Model | DenseNet-121 pretrained on ImageNet, all layers are trained |
| Loss | `BCEWithLogitsLoss` with the positive weight |
| Optimizer | Adam, learning rate 1e-4, weight decay 1e-5 |
| Batch size | 32 |
| Epochs | up to 20, stops after 5 epochs without a better validation AUC |
| Learning rate schedule | halved when the validation AUC stops improving |

The weights of the epoch with the best validation AUC are saved to `ModelWeights/DenseNet121Weights.pth`. This folder is not in the repository. The test data is not used during training.

## Limitations

- **Other diseases:** only 1,093 of the 2,776 cardiomegaly images (39%) show cardiomegaly alone, while the normal images have no disease at all. The model may partly learn "sick or healthy" instead of heart size, so the task is cardiomegaly vs. no finding.
- **View position:** 43% of the cardiomegaly training images are AP views, against 35% of the normal ones. The heart looks larger in AP views, so results should be reported for AP and PA separately.
- **Labels:** the NIH labels were extracted automatically from the radiology reports, so some of them can be wrong.

This project is for education only and must not be used for medical diagnosis.

## Next steps

- [x] Data preprocessing
- [x] Training code for DenseNet-121
- [ ] Run the full training
- [ ] Evaluate overall, by view position, and for cardiomegaly alone vs. with other diseases
- [ ] Grad-CAM heatmaps to check that the model looks at the heart

## Reference

Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", CVPR 2017.
