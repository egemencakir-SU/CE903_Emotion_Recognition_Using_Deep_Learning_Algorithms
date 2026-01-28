import os
import json
import numpy as np

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt


DATA_DIR = "data"
TRAIN_JSON = os.path.join(DATA_DIR, "train.json")
VAL_JSON = os.path.join(DATA_DIR, "val.json")
TEST_JSON = os.path.join(DATA_DIR, "test.json")

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn.keras")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 8
LR = 1e-4

CLASS_NAMES = ["angry", "happy", "neutral", "sad"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}


# ----------------------------
# Load metadata
# ----------------------------

for p in [TRAIN_JSON, VAL_JSON, TEST_JSON]:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing split file: {p}. Run scripts/make_split.py first.")

with open(TRAIN_JSON, "r", encoding="utf-8") as f:
    train_items = json.load(f)
with open(VAL_JSON, "r", encoding="utf-8") as f:
    val_items = json.load(f)
with open(TEST_JSON, "r", encoding="utf-8") as f:
    test_items = json.load(f)

train_paths = [x["path"] for x in train_items]
train_labels = [CLASS_TO_IDX[x["label"]] for x in train_items]

val_paths = [x["path"] for x in val_items]
val_labels = [CLASS_TO_IDX[x["label"]] for x in val_items]

test_paths = [x["path"] for x in test_items]
test_labels = [CLASS_TO_IDX[x["label"]] for x in test_items]

print("Train samples:", len(train_paths))
print("Val samples:", len(val_paths))
print("Test samples:", len(test_paths))
print("Classes:", CLASS_NAMES)


# ----------------------------
# tf.data pipeline
# ----------------------------

def load_image(path, label):
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img_bytes, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.10)
    img = tf.image.random_contrast(img, 0.90, 1.10)
    return img, label

train_ds = tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
train_ds = train_ds.shuffle(buffer_size=min(8000, len(train_paths)), seed=42)
train_ds = train_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
train_ds = train_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_ds = tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
val_ds = val_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

test_ds = tf.data.Dataset.from_tensor_slices((test_paths, test_labels))
test_ds = test_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ----------------------------
# Model (CNN)
# ----------------------------

base = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet"
)
base.trainable = False  # baseline (fast + stable)

inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# ----------------------------
# Train
# ----------------------------

callbacks = [
    keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_accuracy", save_best_only=True, mode="max"
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True
    )
]

# Give more importance to under-performing / under-represented classes
class_weight = {
    CLASS_TO_IDX["angry"]: 1.0,
    CLASS_TO_IDX["happy"]: 1.0,
    CLASS_TO_IDX["neutral"]: 2.0,
    CLASS_TO_IDX["sad"]: 1.3,
}

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weight
)

print(f"\nSaved best model to: {MODEL_PATH}")


# ----------------------------
# Helper to print metrics + CM
# ----------------------------

def evaluate_split(ds, true_labels, title):
    probs = model.predict(ds, verbose=0)
    pred = np.argmax(probs, axis=1)
    true = np.array(true_labels)

    cm = confusion_matrix(true, pred, labels=list(range(len(CLASS_NAMES))))
    print(f"\n=== {title} ===")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(true, pred, target_names=CLASS_NAMES, digits=4))

    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix ({title})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45)
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    plt.tight_layout()
    plt.show()


# ----------------------------
# Evaluate on Val and Test (test is the real score)
# ----------------------------

evaluate_split(val_ds, val_labels, "Validation")
evaluate_split(test_ds, test_labels, "Test")
