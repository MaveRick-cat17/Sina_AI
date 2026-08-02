import os
import cv2
import matplotlib.pyplot as plt

# Folder containing glioma images
folder = "Datasets/Training/glioma"

# Get the first image
image_name = os.listdir(folder)[0]

# Build the full image path
image_path = os.path.join(folder, image_name)

# Read the image
image = cv2.imread(image_path)

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display information
print("Image Name:", image_name)
print("Image Shape:", image.shape)
print("Data Type:", image.dtype)
print("Minimum Pixel Value:", image.min())
print("Maximum Pixel Value:", image.max())

# Show the image
plt.imshow(image)
plt.title("Glioma MRI")
plt.axis("off")
plt.show()