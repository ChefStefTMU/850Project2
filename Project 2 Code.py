import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow import keras

# ---------------------------
# Reproducibility
# ---------------------------
np.random.seed(42)
keras.utils.set_random_seed(42)
AUTOTUNE = tf.data.AUTOTUNE

# ---------------------------
# Parameters
# ---------------------------
height, width, channels = 500, 500, 3
image_shape = (height, width, channels)
batch_size = 32

# ---------------------------
# Dataset directories
# ---------------------------
base_dir   = "./data"
train_dir  = os.path.join(base_dir, "Train")
valid_dir  = os.path.join(base_dir, "Valid")
test_dir   = os.path.join(base_dir, "Test")

# ---------------------------
# Load datasets
# ---------------------------
def load_dataset(directory, shuffle=False):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        seed=42,
        image_size=(height, width),
        batch_size=batch_size,
        shuffle=shuffle
    )

train_ds = load_dataset(train_dir, shuffle=True)
valid_ds = load_dataset(valid_dir)
test_ds  = load_dataset(test_dir)

# ---------------------------
# Class names
# ---------------------------
class_names = train_ds.class_names
print("Class names:", class_names)

# ---------------------------
# Rescaling & Augmentation
# ---------------------------
rescale = tf.keras.layers.Rescaling(1./255)

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(factor=0.2)
])

# ---------------------------
# Prepare datasets function
# ---------------------------
def prepare(ds, augment=False):
    ds = ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=AUTOTUNE)
    
    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=AUTOTUNE)
    
    return ds.prefetch(buffer_size=AUTOTUNE)

train_ds = prepare(train_ds, augment=True)
valid_ds = prepare(valid_ds)
test_ds  = prepare(test_ds)

# ---------------------------
# Model
# ---------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=image_shape),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True
    )

# ---------------------------
# Train model
# ---------------------------
history = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=15,
    batch_size = batch_size,
    callbacks = [early_stop],
    verbose=1
)

# ---------------------------
# Evaluate
# ---------------------------
loss, acc = model.evaluate(test_ds, verbose = 0)
print(f"Test accuracy: {acc:.4f} | Test loss: {loss:.4f}")

# ---------------------------
# Plot training history
# ---------------------------
plt.figure(figsize=(6, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training History')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(6,4))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch")
plt.legend()
plt.grid(True)
plt.show()

model.save("project_2_model.h5")
print("Model Saved")