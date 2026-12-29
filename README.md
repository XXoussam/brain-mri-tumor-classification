# Brain Tumor Classification on MRI Images

A deep learning study that sorts brain MRI images into two classes: tumour or no tumour.
It trains a VGG19 model with transfer learning in three stages, then two CNNs built from scratch.

**Not for medical use.** This is a learning project. It must not be used for diagnosis.

## Stack

Python, TensorFlow / Keras, OpenCV, imutils, scikit-learn, NumPy, pandas, Matplotlib, seaborn, Google Colab.

## Dataset

The script expects a folder named `brain_tumor_dataset` with two subfolders: `yes` (tumour) and `no` (no tumour).
You upload it yourself as a zip file. The images are not in this repo, and the code does not record where they come from.

## Pipeline

```
brain_tumor_dataset/ (yes, no)
        |
        v
Augment: rotate, shift, shear, brightness, flip  (7 images per "yes" scan, 10 per "no" scan)
        |
        v
Crop to the brain: grayscale, blur, threshold, erode, dilate, largest contour
        |
        v
Split into train / valid / test folders  (about 70 / 15 / 15 %)
        |
        v
Train and evaluate the models  (240 x 240 RGB input, 2-class softmax output)
```

## Models

| Model | What is trained |
|---|---|
| VGG19, stage 1 | ImageNet weights frozen, only the new dense layers are trained |
| VGG19, stage 2 | Starts from stage 1, also trains the last two convolution layers |
| VGG19, stage 3 | Starts from stage 2, trains the whole network |
| Custom CNN | 3 blocks (32, 64, 128 filters), batch normalisation, dropout |
| Improved CNN | 4 blocks (64, 128, 256, 512 filters), batch normalisation, dropout |

VGG19 uses SGD and the two CNNs use Adam. The loss is categorical cross-entropy.

## Structure

```
brain_tumor_classification.py   full script, exported from a Colab notebook
requirements.txt                Python packages
```

## How to run

The script uses `/content/` paths and the Colab upload window, so it runs in Google Colab only.
Use a new session with a GPU. Prepare a zip that contains `brain_tumor_dataset/yes` and `brain_tumor_dataset/no`, then run:

```
!git clone https://github.com/XXoussam/brain-mri-tumor-classification.git
!pip install -r brain-mri-tumor-classification/requirements.txt
%run brain-mri-tumor-classification/brain_tumor_classification.py
```

## Results

No score is published here, for two reasons:

- No training output was saved in this repo.
- The scores would not be reliable. The images are augmented **before** the split, so versions of the same scan can be in both the training and test sets. This is data leakage, and it makes scores look better than they are.

The correct fix is to split the original scans first, then augment only the training part. This is not done yet.

## Limits

- The split uses fixed image counts (1,085 "yes" and 979 "no" after augmentation). It fails with fewer images and ignores extra ones.
- The VGG19 stages and the custom CNN are validated and tested on randomly transformed images. Only the improved CNN uses clean ones.
- The improved CNN combines a learning rate schedule with `ReduceLROnPlateau`. Keras does not support both together, so training can stop with an error.
