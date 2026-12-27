# Cardiomegaly Detection from Chest X-Rays

Detecting cardiomegaly (an enlarged heart) from chest X-rays with a DenseNet-121 model.
Project for the course CIT651 Statistical Analysis and Machine Learning.

**Status:** the preprocessing, training and web app are finished. The best model has a validation AUC of 0.936, see [Results](#results). The final evaluation on the test data is not reported yet.

## Files

| File | Purpose |
|---|---|
| `Preprocessing.py` | Functions to read, augment and normalize one X-ray |
| `DataGenerator2D.py` | Loads one split (train, val or test) and gives batches ready for DenseNet-121 |
| `data preprocessing.ipynb` | Loads the three splits, checks one batch and shows sample images |
| `Models.py` | DenseNet-121 pretrained on ImageNet, with one output for cardiomegaly |
| `Evaluation_matrices.py` | AUC, precision, recall, F1 and specificity |
| `Training.py` | Training loop, evaluation, saving the best weights and early stopping |
| `cardiomegaly training_DenseNet121.ipynb` | Trains the model and plots the results of each epoch |
| `Inference.py` | Loads the trained weights, predicts one X-ray and makes the Grad-CAM heatmap |
| `app.py` | Web page to upload an X-ray and see the result |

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

## Installation and running

Run these commands in order, in Anaconda Prompt. Tested on Windows 10 with Python 3.11, PyTorch 2.9.1 and torchvision 0.24.1 (CUDA 12.8), OpenCV 4.11, NumPy 1.26, scikit-learn 1.8, Matplotlib 3.10 and Streamlit 1.53.

**1. Download the code**

```
git clone -b web-app https://github.com/mohamedtarek10/Cardiomegaly-Detection-from-Chest-X-Rays.git
cd Cardiomegaly-Detection-from-Chest-X-Rays
```

**2. Add the dataset**

Copy `cardiomegaly_dataset.zip` into this folder, then extract it. This creates the `train`, `val` and `test` folders and `labels.csv`.

```
tar -xf cardiomegaly_dataset.zip
```

**3. Create the environment**

```
conda create -n torch python=3.11 -y
conda activate torch
```

If you already have an environment named `torch`, only activate it.

**4. Install the packages**

```
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install opencv-python numpy scikit-learn matplotlib notebook "streamlit>=1.53"
```

The first command is for NVIDIA GPUs. Without one, use `pip install torch torchvision`, but the training will be much slower.

**5. Register the environment in Jupyter**

The notebooks use a kernel named `torch`.

```
python -m ipykernel install --user --name torch
```

**6. Check the GPU**

```
python -c "import torch; print('GPU:', torch.cuda.is_available())"
```

It should print `GPU: True`.

**7. Start the training**

```
jupyter notebook "cardiomegaly training_DenseNet121.ipynb"
```

The notebook opens in the browser. Choose **Run > Run All Cells** to start the training. The first run downloads the pretrained weights (31 MB), then the results are printed after each epoch.

To train without opening the browser, use this command instead. The results are saved in the notebook when it finishes:

```
jupyter nbconvert --to notebook --execute --inplace "cardiomegaly training_DenseNet121.ipynb"
```

**8. Start the web app**

After the training has saved the weights in `ModelWeights`, run:

```
streamlit run app.py
```

See [Web app](#web-app) for how to use it. Next time, only `conda activate torch` and the command of step 7 or 8 are needed.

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

The commands to start the training are in [Installation and running](#installation-and-running). The settings are:

| Setting | Value |
|---|---|
| Model | DenseNet-121 pretrained on ImageNet, all layers are trained |
| Loss | `BCEWithLogitsLoss` with the positive weight |
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-5 |
| Batch size | 32 |
| Epochs | up to 100, stops after 15 epochs without a better validation loss (`patience=15`) |
| Monitored metric | validation loss (`monitor='val_loss'`) |
| Learning rate schedule | halved when the validation loss stops improving |

The weights of the epoch with the lowest validation loss are saved to `ModelWeights/DenseNet121Weights_loss.pth`. This folder is not in the repository. Each run overwrites this file, so change `save_path` to keep the weights of an earlier run.

To choose the best epoch with another metric, change `monitor` in `fit` to `'val_auc'`, `'val_f1'`, `'val_recall'`, `'val_precision'` or `'val_specificity'`. To stop the training sooner, use a smaller `patience`.

The test data is not used during training. The last part of the notebook loads the best weights and evaluates them on the test data.

### Optional settings

These settings can reduce overfitting. They are off by default:

| Setting | Where | Example |
|---|---|---|
| Stronger augmentation | `DataGenerator2D` | `augment=dict(max_angle=12, max_shift=0.08, max_zoom=0.12, max_light=0.2)` |
| Larger images | `DataGenerator2D` | `img_size=320` |
| Dropout | `DenseNet121` | `dropout=0.4` (default 0.2) |
| Label smoothing | `fit` | `label_smoothing=0.1` |
| Learning rate warm-up | `fit` | `warmup_epochs=1` |

The web app always uses images of 224 x 224, so a model trained with another size needs the same `img_size` in `predict`.

### Metrics

Accuracy is not used, because about two thirds of the images are normal: a model that always predicts "normal" would get about 67% accuracy without detecting any cardiomegaly. These metrics are used instead:

| Metric | Question it answers |
|---|---|
| Precision | Of the images predicted as cardiomegaly, how many really have it? |
| Recall (sensitivity) | Of the cardiomegaly images, how many are detected? |
| F1 | Balance between precision and recall |
| Specificity | Of the normal images, how many are predicted as normal? |
| AUC | How well are cardiomegaly images ranked above normal ones, at any threshold? |

All of them except AUC use a threshold of 0.5 on the predicted probability.

## Results

These are results on the **validation** data with a threshold of 0.5. The test data was not used to compare the models.

| Model | AUC | Precision | Recall | F1 | Specificity |
|---|---|---|---|---|---|
| **Settings of the notebook (best epoch: 8)** | **0.936** | 0.713 | 0.886 | 0.790 | 0.838 |
| A: learning rate 1e-4 | 0.928 | 0.787 | 0.745 | 0.765 | 0.908 |
| B: A + all the optional settings except larger images, AdamW with weight decay 1e-2 | 0.928 | 0.736 | 0.824 | 0.778 | 0.866 |
| B with another random seed | 0.929 | 0.735 | 0.854 | 0.790 | 0.860 |
| C: B + images of 320 x 320 | 0.933 | 0.685 | 0.880 | 0.771 | 0.816 |
| C with another random seed | 0.923 | 0.650 | 0.907 | 0.757 | 0.777 |

- None of the changes gave a better AUC than the settings of the notebook. The random seed alone changed the AUC by up to 0.01, so small differences are not meaningful.
- All the models start to overfit early: the best epoch was between 4 and 8.
- The best model is weaker on AP views (AUC 0.909) than on PA views (AUC 0.950).

## Web app

The app needs at least one trained `.pth` file in the `ModelWeights` folder. Start it from the project folder:

```
conda activate torch
streamlit run app.py
```

It opens in the browser at `http://localhost:8501`. Upload a frontal chest X-ray (PNG or JPG) to see the result, the model score and a heatmap of the areas that push the model towards cardiomegaly.

The settings are in the sidebar:

| Setting | Use |
|---|---|
| Model weights | Choose one of the `.pth` files in `ModelWeights`, the newest is first |
| Threshold | The result is cardiomegaly when the score reaches this value. A lower value misses fewer cases, but gives more false alarms |
| Show heatmap | Show or hide the Grad-CAM heatmap |

The app uses the CPU and does not save the uploaded images. It warns about images that are colored, very small, very long or without contrast, but it can not recognize every image that is not a chest X-ray.

## Limitations

- **Other diseases:** only 1,093 of the 2,776 cardiomegaly images (39%) show cardiomegaly alone, while the normal images have no disease at all. The model may partly learn "sick or healthy" instead of heart size, so the task is cardiomegaly vs. no finding.
- **View position:** 43% of the cardiomegaly training images are AP views, against 35% of the normal ones. The heart looks larger in AP views, so results should be reported for AP and PA separately.
- **Labels:** the NIH labels were extracted automatically from the radiology reports, so some of them can be wrong.

This project is for education only and must not be used for medical diagnosis.

## Next steps

- [x] Data preprocessing
- [x] Training code for DenseNet-121
- [x] Run the full training and compare different settings
- [ ] Try weights pretrained on chest X-rays (not NIH, because they may have seen the test images)
- [ ] Choose the final threshold on the validation data
- [ ] Evaluate on the test data overall, by view position, and for cardiomegaly alone vs. with other diseases
- [x] Web app with Grad-CAM heatmaps
- [ ] Check on many images that the heatmaps are on the heart

## Reference

Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases", CVPR 2017.
