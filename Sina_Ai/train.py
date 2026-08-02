import matplotlib.pyplot as plt
import os
import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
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

model = Sequential([

    Conv2D(32, (3,3), activation="relu", input_shape=(224,224,3),name="conv1"),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu",name="conv2"),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation="relu",name="last_conv"),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.5),

    Dense(4, activation="softmax")

])
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=1,
    batch_size=32
)
model.summary()
# Save trained model
model.save("models/brain_tumor_model.keras")

print("\nModel Saved Successfully!")
#Accuracy 
plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Sina AI Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("outputs/accuracy.png")
plt.show()
#Loss
plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Sina AI Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.savefig("outputs/loss.png")
plt.show()