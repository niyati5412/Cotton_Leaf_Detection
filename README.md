# Cotton Leaf Disease Detection

Deep learning project that looks at a photo of a cotton leaf and tells whether it is healthy or which problem it has. The model (EfficientNetV2-S, transfer learning) was trained on a dataset combined from two sources, and is served through a small Flask web app.

Course project, Artificial Intelligence and Machine Learning, Chitkara University. Author: Niyati.

## What the web app does

Open the page, upload a photo of a cotton leaf, and the app shows the predicted class. The page also shows the confusion matrix of the model.

The six classes: Bacterial Blight, Curl Virus, Healthy, Herbicide Growth Damage, Leaf Hopper Jassids, Leaf Redding.

## Run it on your computer

The model file (about 132 MB) is stored with Git LFS, so install Git LFS before cloning.

```
git lfs install
git clone https://github.com/niyati5412/Cotton_Leaf_Detection.git
cd Cotton_Leaf_Detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in the browser.

If loading the model fails, install the same TensorFlow version that was used in Colab (in Colab run `print(tf.__version__)`, then `pip install tensorflow==<that version>`).

## Project structure

```
app.py                                 Flask app (loads the model, /predict endpoint)
models/cotton_model_final.keras        trained model (Git LFS)
models/class_names.json                class order used by the model
static/index.html                      web page
static/results/                        confusion matrix shown on the page
results/                               graphs from the training notebook
Cotton_Leaf_Disease_Detection.ipynb    full training notebook (Google Colab)
requirements.txt                       Python packages
```

## Dataset

Images were collected from two sources and merged into one dataset:

| Source | Used for | Images used |
|---|---|---|
| Kaggle: Cotton Disease Dataset (Janmejay Bhoi), CC0-1.0 | Healthy class (fresh cotton leaf and plant images) | 1033 |
| Mendeley Data: SAR-CLD-2024 (original, non-augmented images, real field photos from the National Cotton Research Institute, Gazipur, Bangladesh) | All 6 classes | 2021 |

The seventh Mendeley class (Leaf Variegation, 116 images) was left out because it had too few images. The augmented copies in the Mendeley dataset were not used, so the same photo can never appear in both train and test.

Cleaning: 0 corrupt images found, 22 exact duplicates removed (MD5 hash). Final dataset: 3032 images.

| Class | Images |
|---|---|
| Bacterial Blight | 250 |
| Curl Virus | 431 |
| Healthy | 1268 |
| Herbicide Growth Damage | 280 |
| Leaf Hopper Jassids | 225 |
| Leaf Redding | 578 |

Split per class (stratified, seed 42): 70% train (2120), 15% validation (455), 15% test (457).

![Class distribution](results/1_class_distribution.png)

![Sample images](results/2_sample_images.png)

## Method

1. Images resized to 224 x 224, batch size 32.
2. Augmentation inside the model, training only: horizontal and vertical flip, rotation (12%), zoom (15%).
3. Class weights (square root of balanced weights) to handle class imbalance.
4. Transfer learning with an ImageNet-pretrained backbone, two stages:
   - Stage 1: backbone frozen, train only the new head (6 epochs, learning rate 1e-3).
   - Stage 2: fine-tune the last 100 layers of the backbone, BatchNormalization layers kept frozen (learning rate 2e-5, early stopping on validation accuracy, learning-rate reduction on plateau). Training stopped after 23 epochs and the best epoch (18) was restored.
5. Head: global average pooling, dropout 0.3, dense softmax layer with 6 outputs.
6. The test set was used once, on the final model only. All model choices were made on the validation set.

## Results

Model comparison on the validation set:

| Model | Validation accuracy |
|---|---|
| MobileNetV2 (first attempt) | 94.07% |
| EfficientNetV2-S (final model) | 97.14% |
| Ensemble of both (not used) | 97.58% |

The ensemble was only 2 validation images better, so the single EfficientNetV2-S model was kept for simplicity.

Final result on the unseen test set (457 images): accuracy 97.16%, loss 0.1024.

| Class | Precision | Recall | F1-score | Test images |
|---|---|---|---|---|
| Bacterial Blight | 0.94 | 0.89 | 0.92 | 38 |
| Curl Virus | 0.95 | 0.97 | 0.96 | 65 |
| Healthy | 1.00 | 0.98 | 0.99 | 191 |
| Herbicide Growth Damage | 1.00 | 1.00 | 1.00 | 42 |
| Leaf Hopper Jassids | 0.87 | 0.97 | 0.92 | 34 |
| Leaf Redding | 0.97 | 0.97 | 0.97 | 87 |
| Macro average | 0.96 | 0.96 | 0.96 | 457 |

![Confusion matrix](results/3_confusion_matrix.png)

![F1 score per class](results/4_f1_per_class.png)

## Limitations

- Almost all disease images come from one dataset collected in one region and season (Bangladesh, October 2023 to January 2024). Performance on cotton fields elsewhere is not verified.
- Most Healthy images (1033 of 1268) come from a different source than the disease images, so the model may partly use image style as a hint. A test on fresh photos from other fields is needed.
- The split is random. Photos taken of the same plant can look very similar, so the test accuracy may be slightly optimistic.
- Bacterial Blight is the weakest class (recall 0.89); it is sometimes confused with Leaf Redding.

## Training notebook

`Cotton_Leaf_Disease_Detection.ipynb` contains the whole pipeline: download, cleaning, split, training, evaluation, graphs and live prediction. To run it, open it in Google Colab with a T4 GPU runtime and run Steps 1 to 25 from top to bottom (about 30 minutes). Step 2 asks for a Kaggle API token (kaggle.com, Settings, API, Create New Token); never commit your token. Everything is saved in a Google Drive folder named `Cotton_Project_v2`. Later, Steps 26 to 30 reload the saved model.

## Data credits

- Kaggle: Cotton Disease Dataset, Janmejay Bhoi, https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset
- Mendeley: Bishshash, Pryama; Nirob, Md Asraful Sharker; Shikder, Md. Habibur; Sarower, Afjal (2024), "SAR-CLD-2024: A Comprehensive Dataset for Cotton Leaf Disease Detection", Mendeley Data, V1, doi: 10.17632/b3jy2p6k8w.1
