"""
Re:Focus — Vision Model Training Pipeline
train/train_vision.py

Fine-tunes MobileNetV2 (ImageNet pre-trained) to output 3 Re:Focus classes:
    0 — real_human    (person is present)
    1 — empty_room    (no significant subjects)
    2 — objects_only  (objects present, no person)

Output: models/refocus_vision.onnx
The ONNX model is loaded by VisionDetector in trained mode.

Input requirements:
    Input shape : (1, 96, 96, 1) — grayscale, matching ESP32 TFLite model
    Training data directory layout:
        data/vision/
            real_human/     ← images of people (JPEG/PNG)
            empty_room/     ← images of empty environments
            objects_only/   ← images of objects without people

Recommended dataset sizes (from Re:Focus IDP Final Report):
    real_human   : ~3,800 images
    empty_room   : ~3,500 images
    objects_only : ~2,700 images
    Total        : ~10,000+ labelled images

Sources:
    - Open Images V7 (https://storage.googleapis.com/openimages/web/index.html)
    - Custom environment captures
    - Augmentation: flip, brightness ±20%, Gaussian blur, rotation ±15°

Usage:
    python train/train_vision.py \
        --data_dir data/vision \
        --output models/refocus_vision.onnx \
        --epochs 25 \
        --batch_size 32

Hardware recommendation: Google Colab T4 GPU (free tier is sufficient).
"""

import argparse
import os
import sys

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Re:Focus 3-class vision model"
    )
    parser.add_argument('--data_dir',   default='data/vision',
                        help='Root directory with class subdirectories')
    parser.add_argument('--output',     default='models/refocus_vision.onnx',
                        help='Output path for ONNX model')
    parser.add_argument('--epochs',     type=int, default=25)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--img_size',   type=int, default=96,
                        help='Input image size (must be 96 to match ESP32 model)')
    parser.add_argument('--val_split',  type=float, default=0.15)
    parser.add_argument('--test_split', type=float, default=0.15)
    parser.add_argument('--seed',       type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    try:
        import numpy as np
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        import cv2
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install: pip install tensorflow opencv-python numpy")
        sys.exit(1)

    print("=" * 60)
    print("Re:Focus Vision Model Training")
    print(f"  TensorFlow {tf.__version__}")
    print(f"  GPUs: {len(tf.config.list_physical_devices('GPU'))}")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Data generators
    # ------------------------------------------------------------------
    CLASS_NAMES = ['real_human', 'empty_room', 'objects_only']
    IMG_SIZE = args.img_size

    def preprocess(img):
        """Resize → grayscale → normalise. Matches ESP32 inference pipeline."""
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=-1)  # (96, 96, 1)

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess,
        validation_split=args.val_split + args.test_split,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        rotation_range=15,
        zoom_range=0.1,
    )
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess,
        validation_split=args.val_split + args.test_split,
    )

    train_gen = train_datagen.flow_from_directory(
        args.data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        classes=CLASS_NAMES,
        class_mode='categorical',
        batch_size=args.batch_size,
        subset='training',
        seed=args.seed,
    )
    val_gen = val_datagen.flow_from_directory(
        args.data_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode='grayscale',
        classes=CLASS_NAMES,
        class_mode='categorical',
        batch_size=args.batch_size,
        subset='validation',
        seed=args.seed,
    )

    print(f"Training samples  : {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Class indices     : {train_gen.class_indices}")

    # ------------------------------------------------------------------
    # Model — MobileNetV2 adapted for grayscale 96×96 input
    # ------------------------------------------------------------------
    # MobileNetV2 expects 3 channels; we repeat the grayscale channel ×3.
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = layers.Concatenate()([inputs, inputs, inputs])            # (96, 96, 3)
    x = layers.Rescaling(2.0, offset=-1.0)(x)                    # [-1, 1] for MobileNetV2

    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        alpha=0.35,       # Lightweight variant — matches ESP32 memory budget
        include_top=False,
        weights='imagenet',
    )
    # Freeze base initially; fine-tune later
    base.trainable = False

    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)

    model = keras.Model(inputs, outputs, name='refocus_vision')
    model.summary()

    # ------------------------------------------------------------------
    # Phase 1: Train classifier head only
    # ------------------------------------------------------------------
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6),
        keras.callbacks.ModelCheckpoint(
            'models/refocus_vision_best.keras',
            save_best_only=True,
            monitor='val_accuracy',
        ),
    ]

    print("\n--- Phase 1: Training classifier head ---")
    history1 = model.fit(
        train_gen,
        epochs=min(args.epochs // 2, 12),
        validation_data=val_gen,
        callbacks=callbacks,
    )

    # ------------------------------------------------------------------
    # Phase 2: Fine-tune top layers of base model
    # ------------------------------------------------------------------
    base.trainable = True
    # Only unfreeze the last 20 layers
    for layer in base.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    print("\n--- Phase 2: Fine-tuning top base layers ---")
    history2 = model.fit(
        train_gen,
        epochs=args.epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        initial_epoch=len(history1.history['loss']),
    )

    # ------------------------------------------------------------------
    # Export to ONNX
    # ------------------------------------------------------------------
    print("\n--- Exporting to ONNX ---")
    try:
        import tf2onnx
        import onnx

        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        input_signature = [
            tf.TensorSpec(shape=(None, IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32)
        ]
        onnx_model, _ = tf2onnx.convert.from_keras(
            model, input_signature=input_signature, opset=13
        )
        onnx.save_model(onnx_model, args.output)
        print(f"✓ ONNX model saved to {args.output}")
        print("  Copy to models/ directory, then restart the simulator.")

    except ImportError:
        print("tf2onnx not installed — saving as SavedModel instead.")
        model.save('models/refocus_vision_savedmodel')
        print("  Install tf2onnx to export to ONNX: pip install tf2onnx onnx")

    # Final validation accuracy
    val_results = model.evaluate(val_gen, verbose=0)
    print(f"\nFinal validation accuracy: {val_results[1]:.1%}")
    print("Target: ≥90% (Re:Focus IDP spec)")


if __name__ == '__main__':
    main()
