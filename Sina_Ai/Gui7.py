
from report import generate_report
import os
from datetime import datetime

import cv2
import numpy as np
import tensorflow as tf

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageTk

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

# Load Model 

MODEL_PATH = "models/brain_tumor_model.keras"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    messagebox.showerror("Model Error", str(e))
    raise

CLASSES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

report_data = {}
selected_image = None

# Window

root = tk.Tk()
root.title("SINA AI")
root.geometry("1200x750")
root.configure(bg="#F5F9FC")

root.grid_columnconfigure(0, weight=1)
root.grid_columnconfigure(1, weight=1)
root.grid_rowconfigure(1, weight=1)

# Title

title = tk.Label(
    root,
    text="🧠 SINA AI",
    font=("Segoe UI", 30, "bold"),
    fg="#1565C0",
    bg="#F5F9FC"
)

title.grid(row=0, column=0, columnspan=2, pady=(20, 5))

subtitle = tk.Label(
    root,
    text="Brain MRI Analysis System",
    font=("Segoe UI", 13),
    fg="#607D8B",
    bg="#F5F9FC"
)

subtitle.grid(row=1, column=0, columnspan=2, pady=(0, 15))

# LEFT PANEL

left_panel = tk.Frame(root, bg="#F4F8FB")
left_panel.grid(row=2, column=0, sticky="nsew", padx=15, pady=10)

# RIGHT PANEL


right_panel = tk.Frame(root, bg="#F4F8FB")
right_panel.grid(row=2, column=1, sticky="nsew", padx=15, pady=10)

# Patient Information


patient_frame = tk.LabelFrame(
    left_panel,
    text="👤 Patient Information",
    font=("Segoe UI", 12, "bold"),
    fg="#1565C0",
    bg="white",
    padx=10,
    pady=10
)

patient_frame.pack(fill="x")

patient_frame.pack(fill="x", pady=10)




labels = [
    "Patient Name",
    "Patient ID",
    "Age"
]

entries = []

for i, text in enumerate(labels):

    tk.Label(
        patient_frame,
        text=text,
        bg="white"
    ).grid(row=i, column=0, sticky="w", pady=5)

    e = tk.Entry(
    patient_frame,
    width=30,
    font=("Segoe UI", 11),
    relief="solid",
    bd=1
)

    e.grid(row=i, column=1, padx=10)

    entries.append(e)

name_entry = entries[0]
id_entry = entries[1]
age_entry = entries[2]

tk.Label(
    patient_frame,
    text="Gender",
    bg="white"
).grid(row=3, column=0, sticky="w")

gender = ttk.Combobox(
    patient_frame,
    values=["Male", "Female", "Other"],
    width=15,
    state="readonly"
)

gender.current(0)
gender.grid(row=3, column=1, sticky="w", padx=10)

# MRI Image

tk.Label(
    left_panel,
    text="MRI Scan",
    font=("Arial", 18, "bold"),
    bg="#F4F8FB",
    fg="#1565C0"
).pack(pady=(20,10))

image_canvas = tk.Canvas(
    left_panel,
    width=320,
    height=320,
    bg="white",
    highlightbackground="black",
    highlightthickness=1
)

image_canvas.pack(pady=10)

# AI Analysis

analysis_frame = tk.LabelFrame(
    right_panel,
    text="AI Analysis",
    font=("Arial",12,"bold"),
    bg="white",
    fg="#1565C0",
    padx=10,
    pady=10
)

analysis_frame.pack(fill="x")

prediction_label = tk.Label(
    analysis_frame,
    text="No MRI Selected",
    font=("Arial",18,"bold"),
    bg="white",
    fg="red"
)

prediction_label.pack(pady=10)

confidence_label = tk.Label(
    analysis_frame,
    text="Overall Confidence:",
    font=("Arial",14),
    bg="white"
)

confidence_label.pack()

# Prediction Probability

prob_frame = tk.LabelFrame(
    right_panel,
    text="Prediction Probabilities",
    font=("Arial", 12, "bold"),
    bg="white",
    fg="#1565C0",
    padx=10,
    pady=10
)

prob_frame.pack(fill="x", pady=20)

progress_bars = {}
percentage_labels = {}

for disease in CLASSES:

    row = tk.Frame(prob_frame, bg="white")
    row.pack(fill="x", pady=5)
    tk.Label(
        row,
        text=disease,
        width=12,
        anchor="w",
        bg="white",
        font=("Arial", 11)
    ).pack(side="left")

    bar = ttk.Progressbar(
        row,
        orient="horizontal",
        mode="determinate",
        maximum=100,
        length=240
    )
    bar.pack(side="left", padx=10)

    percent = tk.Label(
        row,
        text="0.00%",
        width=8,
        bg="white"
    )
    percent.pack(side="left")

    progress_bars[disease] = bar
    percentage_labels[disease] = percent

# MRI Prediction Function

def open_image():

    global selected_image
    global report_data

    filepath = filedialog.askopenfilename(
        title="Select MRI Image",
        filetypes=[
            ("Image Files", "*.png *.jpg *.jpeg")
        ]
    )

    if filepath == "":
        return

    selected_image = filepath

    # Display MRI Image

    pil_img = Image.open(filepath)

    # Keep aspect ratio
    pil_img.thumbnail((320, 320))

    photo = ImageTk.PhotoImage(pil_img)

    image_canvas.delete("all")

    image_canvas.create_image(
        160,
        160,
        image=photo
    )

    image_canvas.image = photo

    # Prepare image for TensorFlow

    img = cv2.imread(filepath)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    probabilities = prediction[0]

    predicted_index = np.argmax(probabilities)

    diagnosis = CLASSES[predicted_index]

    confidence = probabilities[predicted_index] * 100

    # Update Diagnosis

    prediction_label.config(
        text=f"Diagnosis: {diagnosis}",
        fg="green" if diagnosis == "No Tumor" else "#C62828"
    )
   

    confidence_label.config(
        text=f"Overall Confidence: {confidence:.2f}%"
    )

    # Update Progress Bars

    for i, disease in enumerate(CLASSES):

        value = float(probabilities[i] * 100)

        progress_bars[disease]["value"] = value

        percentage_labels[disease].config(
            text=f"{value:.2f}%"
        )

    # Store report data

    report_data = {

    
        "name": name_entry.get(),

        "id": id_entry.get(),

        "age": age_entry.get(),

        "gender": gender.get(),

        "diagnosis": diagnosis,

        "confidence": confidence,

        "probabilities": {

            CLASSES[i]: float(probabilities[i] * 100)

            for i in range(len(CLASSES))
        }
    }

    print("REPORT DATA:", report_data)


# Buttons

button_frame = tk.Frame(
    right_panel,
    bg="#F4F8FB"
)

button_frame.pack(pady=10)

choose_btn = tk.Button(
    button_frame,
    text="Choose MRI Image",
    font=("Arial", 12, "bold"),
    bg="#1976D2",
    fg="white",
    width=22,
    height=2,
    command=open_image
)

pdf_btn = tk.Button(
    button_frame,
    text="Generate PDF Report",
    font=("Arial", 12, "bold"),
    bg="#2E7D32",
    fg="white",
    width=22,
    height=2,
    command=lambda: generate_report(
        report_data,
        selected_image
    )
)

choose_btn.pack(side="left", padx=10)

pdf_btn.pack(side="left", padx=10)

root.mainloop()

