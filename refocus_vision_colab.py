# Re:Focus — Vision Model Training (Google Colab)
# ================================================
# This file is structured as a Colab notebook.
# Each section marked [CELL] is a separate code cell.
#
# Instructions:
#   1. Go to colab.research.google.com
#   2. File → New notebook
#   3. Copy each [CELL] block into a separate cell in order
#   4. Runtime → Change runtime type → T4 GPU
#   5. Run cells top to bottom

# ============================================================
# [CELL 1] — Mount Google Drive
# ============================================================
"""
from google.colab import drive
drive.mount('/content/drive')

# Verify the ZIP is visible — update the path if yours differs
import os
zip_path = '/content/drive/MyDrive/data_vision.zip'
print('ZIP found:', os.path.exists(zip_path))
print('ZIP size :', round(os.path.getsize(zip_path) / 1e6, 1), 'MB')
"""

# ============================================================
# [CELL 2] — Extract dataset
# ============================================================
"""
import zipfile, os

zip_path    = '/content/drive/MyDrive/data_vision.zip'
extract_dir = '/content/data/vision'

os.makedirs(extract_dir, exist_ok=True)

print('Extracting...')
with zipfile.ZipFile(zip_path, 'r') as z:
    z.extractall('/content/data')

# Confirm class counts
for cls in ['real_human', 'empty_room', 'objects_only']:
    cls_dir = os.path.join(extract_dir, cls)
    n = len(os.listdir(cls_dir)) if os.path.isdir(cls_dir) else 0
    print(f'  {cls:15s}: {n} images')
"""

# ============================================================
# [CELL 3] — Install tf2onnx (TensorFlow is pre-installed on Colab)
# ============================================================
"""
!pip install -q tf2onnx onnx
import tensorflow as tf
print('TensorFlow:', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
"""

# ============================================================
# [CELL 4] — Configuration
# ============================================================
"""
IMG_SIZE     = 96
BATCH_SIZE   = 32
EPOCHS       = 25
DATA_DIR     = '/content/data/vision'
MODEL_DIR    = '/content/models'
CLASS_NAMES  = ['real_human', 'empty_room', 'objects_only']

import os
os.makedirs(MODEL_DIR, exist_ok=True)
"""

# ============================================================
# [CELL 5] — Build data pipelines
# ============================================================
"""
import tensorflow as tf
import numpy as np

def preprocess(image, label):
    # Grayscale → repeat to 3 channels for MobileNetV2 input
    image = tf.image.rgb_to_grayscale(image)          # (96, 96, 1)
    image = tf.repeat(image, 3, axis=-1)              # (96, 96, 3)
    image = tf.cast(image, tf.float32) / 127.5 - 1.0 # [-1, 1] for MobileNetV2
    return image, label

def augment(image, label):
    image, label = preprocess(image, label)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    return image, label

# Count total images
total = sum(
    len(os.listdir(os.path.join(DATA_DIR, c)))
    for c in CLASS_NAMES
    if os.path.isdir(os.path.join(DATA_DIR, c))
)
val_size  = int(total * 0.15)
test_size = int(total * 0.15)
print(f'Total images : {total}')
print(f'Val size     : {val_size}')
print(f'Test size    : {test_size}')

# Load full dataset
full_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    class_names=CLASS_NAMES,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=None,
    shuffle=True,
    seed=42,
)

# Split into train / val / test
full_ds   = full_ds.shuffle(total, seed=42)
test_ds   = full_ds.take(test_size)
val_ds    = full_ds.skip(test_size).take(val_size)
train_ds  = full_ds.skip(test_size + val_size)

train_ds = (train_ds
    .map(augment,    num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE))

val_ds = (val_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE))

test_ds = (test_ds
    .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE))

print('Pipelines ready.')
"""

# ============================================================
# [CELL 6] — Build model (MobileNetV2, alpha=0.35)
# ============================================================
"""
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2

inputs  = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
base    = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    alpha=0.35,           # Lightweight — fits ESP32 memory budget
    include_top=False,
    weights='imagenet',
)
base.trainable = False    # Freeze for Phase 1

x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)

model = Model(inputs, outputs, name='refocus_vision')
model.summary()
"""

# ============================================================
# [CELL 7] — Phase 1: train classifier head only (~5 min)
# ============================================================
"""
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-6),
    tf.keras.callbacks.ModelCheckpoint(
        f'{MODEL_DIR}/best_phase1.keras',
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1,
    ),
]

print('Phase 1: training classifier head...')
history1 = model.fit(
    train_ds,
    epochs=12,
    validation_data=val_ds,
    callbacks=callbacks,
    verbose=1,
)
print(f"Phase 1 best val accuracy: {max(history1.history['val_accuracy']):.1%}")
"""

# ============================================================
# [CELL 8] — Phase 2: fine-tune top layers (~10 min)
# ============================================================
"""
# Unfreeze the top 20 layers of the base model
base.trainable = True
for layer in base.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),   # Lower LR for fine-tuning
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'],
)

callbacks2 = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
    tf.keras.callbacks.ModelCheckpoint(
        f'{MODEL_DIR}/best_phase2.keras',
        save_best_only=True,
        monitor='val_accuracy',
        verbose=1,
    ),
]

print('Phase 2: fine-tuning top base layers...')
history2 = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=callbacks2,
    initial_epoch=len(history1.history['loss']),
    verbose=1,
)
print(f"Phase 2 best val accuracy: {max(history2.history['val_accuracy']):.1%}")
"""

# ============================================================
# [CELL 9] — Evaluate on held-out test set
# ============================================================
"""
loss, acc = model.evaluate(test_ds, verbose=0)
print(f'Test accuracy : {acc:.1%}  (target >= 90%)')
print(f'Test loss     : {loss:.4f}')

# Per-class breakdown
import numpy as np
y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

print()
print('Per-class accuracy:')
for i, cls in enumerate(CLASS_NAMES):
    mask     = y_true == i
    cls_acc  = (y_pred[mask] == y_true[mask]).mean()
    print(f'  {cls:15s}: {cls_acc:.1%}  ({mask.sum()} samples)')
"""

# ============================================================
# [CELL 10] — Export to ONNX
# ============================================================
"""
import tf2onnx
import onnx
import tensorflow as tf

onnx_path = f'{MODEL_DIR}/refocus_vision.onnx'

input_signature = [
    tf.TensorSpec(shape=(None, IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32, name='input')
]

print('Exporting to ONNX...')
onnx_model, _ = tf2onnx.convert.from_keras(
    model,
    input_signature=input_signature,
    opset=13,
    output_path=onnx_path,
)

size_mb = os.path.getsize(onnx_path) / 1e6
print(f'Saved: {onnx_path}  ({size_mb:.1f} MB)')

# Quick sanity check
onnx_model = onnx.load(onnx_path)
onnx.checker.check_model(onnx_model)
print('ONNX model validated OK.')
"""

# ============================================================
# [CELL 11] — Copy model to Drive for download
# ============================================================
"""
import shutil

drive_output = '/content/drive/MyDrive/refocus_vision.onnx'
shutil.copy(onnx_path, drive_output)
print(f'Model copied to Google Drive: {drive_output}')
print()
print('Next steps:')
print('  1. Go to Google Drive and download refocus_vision.onnx')
print('  2. Place it in your simulator models/ folder')
print('  3. Restart the simulator — it will auto-load the trained model')
"""
