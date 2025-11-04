import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------------------
# Parameters
# ---------------------------
height, width, channels = 500, 500, 3
image_shape = (height, width, channels)

# ---------------------------
# Load trained model
# ---------------------------
model = keras.models.load_model("project_2_model.h5")
print("Model Loaded")

# ---------------------------
# Class names
# ---------------------------
class_names = ['crack', 'missing-head', 'paint-off']

# ---------------------------
# Prediction function
# ---------------------------
def predict_image(image_path, true_label):
    # Load & preprocess image
    img = keras.preprocessing.image.load_img(image_path, target_size=(height, width))
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # Model prediction
    predictions = model.predict(img_batch)
    pred_probs = predictions[0]
    pred_idx = np.argmax(pred_probs)
    pred_label = class_names[pred_idx]

    # Display image
    plt.imshow(img_array)
    plt.axis("off")

    # Title with predicted and true labels
    plt.title(
        f"True: {true_label}\nPredicted: {pred_label}",
        fontsize=12,
        color="black",
        weight="bold"
    )

    # Display probabilities (bottom-right corner)
    y_start = 0.15
    for i, name in enumerate(class_names):
        plt.text(
            0.98, y_start - i * 0.05,
            f"{name}: {pred_probs[i]*100:.1f}%",
            color="limegreen",
            fontsize=10,
            ha="right",
            va="bottom",
            transform=plt.gca().transAxes
        )
    plt.show()
    return pred_label, pred_probs

# ---------------------------
# Test images
# ---------------------------
test_images = {
    "crack": "./data/Test/crack/test_crack.jpg",
    "missing-head": "./data/Test/missing-head/test_missinghead.jpg",
    "paint-off": "./data/Test/paint-off/test_paintoff.jpg"
}

# ---------------------------
# Run predictions
# ---------------------------
for true_label, path in test_images.items():
    if os.path.exists(path):
        print(f"\nTesting image: {path}")
        pred_label, pred_probs = predict_image(path, true_label)

        for name, prob in zip(class_names, pred_probs):
            print(f"{name:<15}: {prob*100:.2f}%")

        print(f"Predicted: {pred_label} | True: {true_label}")