import tensorflow as tf
import cv2
import numpy as np
import os

# Load trained model
model = tf.keras.models.load_model("models/brain_tumor_model.keras")

# Class names
classes = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]
BASE_DIR = os.path.dirname(__file__)
image_path = os.path.join(
    BASE_DIR,
    "Datasets",
    "Testing",
    "glioma",
    "Te-gl_10.jpg"
)

image = cv2.imread(image_path)

if image is None:
    print("Image not found!")
    print(image_path)
    exit()

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (224, 224))
image = image.astype("float32") / 255.0
image = np.expand_dims(image, axis=0)
prediction = model.predict(image)
predicted_class = np.argmax(prediction)

print("\n🧠 SINA AI Prediction\n")

for i, disease in enumerate(classes):
    print(f"{disease:12} : {prediction[0][i]*100:.2f}%")

print("\nFinal Prediction:", classes[predicted_class])
print(f"Confidence: {prediction[0][predicted_class]*100:.2f}%")