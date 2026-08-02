import os
import cv2
import matplotlib.pyplot as plt

# Base folder of the project
BASE_DIR = os.path.dirname(__file__)

# Path to glioma images
folder = os.path.join(BASE_DIR, "Datasets", "Training", "glioma")

# First MRI image
image_name = os.listdir(folder)[0]
image_path = os.path.join(folder, image_name)

# Read image
image = cv2.imread(image_path)

# Convert BGR → RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Resize image
# Store original size
original_shape = image.shape

# Resize image
image = cv2.resize(image, (224, 224))

print("Original Shape:", original_shape)
print("Resized Shape:", image.shape)

plt.imshow(image)
plt.title("Resized MRI (224x224)")
plt.axis("off")
plt.show()