import tensorflow as tf
import numpy as np
import cv2
import os

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load trained model
model = tf.keras.models.load_model("models/brain_tumor_model.keras")

# Classes
classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

images = []
labels = []

# Load Testing Dataset
for label, disease in enumerate(classes):

    folder = os.path.join("Datasets", "Testing", disease)

    print(f"Loading {disease}...")

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        image = cv2.imread(path)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(image, (224,224))

        image = image.astype("float32") / 255.0

        images.append(image)
        labels.append(label)

images = np.array(images)
labels = np.array(labels)

print("\nTesting Images:", images.shape)
print("\nRunning Predictions...")

predictions = model.predict(images)

predicted_labels = np.argmax(predictions, axis=1)
print("\nClassification Report\n")

print(classification_report(
    labels,
    predicted_labels,
    target_names=classes
))
cm = confusion_matrix(labels, predicted_labels)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

disp.plot(cmap="Blues")

plt.title("Sina AI Confusion Matrix")

plt.savefig("outputs/confusion_matrix.png")

plt.show()