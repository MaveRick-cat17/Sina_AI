from sklearn.model_selection import train_test_split
import os
import cv2
import numpy as np

# Base directory
BASE_DIR = os.path.dirname(__file__)

# Dataset path
DATASET_PATH = os.path.join(BASE_DIR, "Datasets", "Training")

# Class names
classes = ["glioma", "meningioma", "notumor", "pituitary"]

images = []
labels = []

# Loop through every class
for label, class_name in enumerate(classes):

    folder = os.path.join(DATASET_PATH, class_name)

    print(f"Loading {class_name}...")

    for image_name in os.listdir(folder):

        image_path = os.path.join(folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (224, 224))

        images.append(image)

        labels.append(label)

print("\nDataset Loaded Successfully!")

print("Total Images:", len(images))
print("Total Labels:", len(labels))

images = np.array(images)
labels = np.array(labels)

# Normalize pixel values
images = images.astype("float32") / 255.0

print("\nAfter Normalization")
print("Minimum Pixel Value:", images.min())
print("Maximum Pixel Value:", images.max())
print("Data Type:", images.dtype)

print("Images Shape:", images.shape)
print("Labels Shape:", labels.shape)

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("\nDataset Split Complete!")
print("Training Images:", X_train.shape)
print("Validation Images:", X_val.shape)
print("Training Labels:", y_train.shape)
print("Validation Labels:", y_val.shape)