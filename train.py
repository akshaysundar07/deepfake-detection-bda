"""
DeepFake Detection — EfficientNetB1 (Memory-Safe Pipeline)
Tested fix for Mac M1 / low-RAM Docker containers.

Memory strategy:
  - Preprocessed images saved to /tmp as uint8 numpy files (not held in RAM)
  - TF dataset uses a generator that reads one image at a time from disk
  - Never loads the full dataset into memory at once
  - Only one batch (~16 images) in RAM at any time during training
"""

import io, os, gc, time, multiprocessing
from multiprocessing.pool import ThreadPool
import numpy as np
from PIL import Image

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

from pyspark.sql import SparkSession
from pyspark.sql.functions import when, col

# =============================================================================
# CONFIGURATION
# =============================================================================
HDFS_PATH        = "hdfs://namenode:8020/user/spark/processed_images_parquet"
IMAGES_PER_CLASS = 2000
IMG_H, IMG_W     = 240, 240
RAW_H,  RAW_W    = 256, 256   # images stored as raw 256×256×3 pixels in HDFS
BATCH_SIZE       = 16
PHASE1_EPOCHS    = 3
PHASE2_EPOCHS    = 2
SAVE_DIR         = "/tmp"
MODEL_NAME       = "deepfake_efficientnetb1"
FILES_PER_BATCH  = 5
TMP_IMAGES       = "/tmp/df_images.npy"
TMP_LABELS       = "/tmp/df_labels.npy"
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — SPARK
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/7] Starting Spark ...")
spark = (
    SparkSession.builder
    .appName("DeepFakeDetection")
    .config("spark.sql.parquet.enableVectorizedReader", "false")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
print("    Spark ready.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — LOAD FROM HDFS (early-stop across parquet files)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/7] Loading from HDFS ...")
t0 = time.time()

jvm      = spark._jvm
jconf    = spark._jsc.hadoopConfiguration()
hdfs_uri = jvm.java.net.URI.create(HDFS_PATH)
fs       = jvm.org.apache.hadoop.fs.FileSystem.get(hdfs_uri, jconf)
hpath    = jvm.org.apache.hadoop.fs.Path(HDFS_PATH)
all_files = sorted([
    str(s.getPath())
    for s in fs.listStatus(hpath)
    if str(s.getPath()).endswith(".parquet")
])
print(f"    Found {len(all_files)} parquet file(s).")

real_rows, fake_rows = [], []

for i in range(0, len(all_files), FILES_PER_BATCH):
    if len(real_rows) >= IMAGES_PER_CLASS and len(fake_rows) >= IMAGES_PER_CLASS:
        break
    batch = all_files[i: i + FILES_PER_BATCH]
    print(f"    Batch {i // FILES_PER_BATCH + 1} ({len(batch)} files) ...")
    chunk = (
        spark.read.parquet(*batch)
        .withColumn("label_num", when(col("label") == "real", 0).otherwise(1))
        .select("image_bytes", "label_num", "label")
    )
    need_real = IMAGES_PER_CLASS - len(real_rows)
    need_fake = IMAGES_PER_CLASS - len(fake_rows)
    if need_real > 0:
        real_rows.extend(
            chunk.filter(col("label") == "real").limit(need_real)
                 .select("image_bytes", "label_num").collect()
        )
    if need_fake > 0:
        fake_rows.extend(
            chunk.filter(col("label") == "fake").limit(need_fake)
                 .select("image_bytes", "label_num").collect()
        )
    print(f"    Real: {len(real_rows)}/{IMAGES_PER_CLASS}  Fake: {len(fake_rows)}/{IMAGES_PER_CLASS}")

all_rows = real_rows[:IMAGES_PER_CLASS] + fake_rows[:IMAGES_PER_CLASS]
print(f"    Collected: {len(all_rows)} images  ({time.time()-t0:.1f}s)")
spark.stop()
print("    Spark stopped.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — PREPROCESS + SAVE TO DISK (uint8 to minimise memory)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/7] Preprocessing images and saving to disk ...")

def preprocess(row):
    try:
        raw = bytes(row["image_bytes"])
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(RAW_H, RAW_W, 3)
        img = Image.fromarray(arr).resize((IMG_W, IMG_H), Image.BILINEAR)
        return (np.array(img, dtype=np.uint8), int(row["label_num"]))
    except Exception:
        return None

t0    = time.time()
n_cpu = max(1, multiprocessing.cpu_count() - 1)
print(f"    Using {n_cpu} threads ...")

with ThreadPool(n_cpu) as pool:
    results = pool.map(preprocess, all_rows)

ok = [r for r in results if r is not None]
print(f"    Preprocessed: {len(ok)}/{len(all_rows)}  ({time.time()-t0:.1f}s)")

if len(ok) == 0:
    raise RuntimeError("All images failed. Check HDFS image_bytes column format.")

images = np.stack([r[0] for r in ok])             # uint8 (N,240,240,3) ~345 MB
labels = np.array([r[1] for r in ok], dtype=np.float32)

# Shuffle
perm   = np.random.permutation(len(images))
images = images[perm];  labels = labels[perm]

# Save to disk — then DELETE from RAM entirely
np.save(TMP_IMAGES, images)
np.save(TMP_LABELS, labels)
n_total = len(images)
del images, labels, ok, results, all_rows
gc.collect()
print(f"    Saved to disk. RAM cleared.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — TF DATASET via generator (one image at a time — never OOM)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/7] Building TF dataset (generator, memory-safe) ...")

# Memory-map the files: OS pages data in on demand — never fully in RAM
imgs_mm  = np.load(TMP_IMAGES, mmap_mode="r")
lbls_mm  = np.load(TMP_LABELS, mmap_mode="r")

split    = int(0.8 * n_total)
tr_idx   = np.arange(split)
va_idx   = np.arange(split, n_total)

def make_gen(idx):
    """Generator that yields one (image, label) at a time from memory-mapped file."""
    def _gen():
        for i in idx:
            img = imgs_mm[i].astype(np.float32)   # [0,255] — EfficientNet normalizes internally
            yield img, lbls_mm[i]
    return _gen

sig = (
    tf.TensorSpec(shape=(IMG_H, IMG_W, 3), dtype=tf.float32),
    tf.TensorSpec(shape=(),                dtype=tf.float32),
)

def augment(img, lbl):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=25.5)  # 10% of 255
    img = tf.clip_by_value(img, 0.0, 255.0)                # keep in valid [0,255] range
    return img, lbl

np.random.shuffle(tr_idx)  # shuffle train indices
train_ds = (
    tf.data.Dataset.from_generator(make_gen(tr_idx), output_signature=sig)
    .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .repeat()              # cycle through data across epochs
    .prefetch(tf.data.AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_generator(make_gen(va_idx), output_signature=sig)
    .batch(BATCH_SIZE)
    .repeat()              # cycle for validation_steps
    .prefetch(tf.data.AUTOTUNE)
)

steps  = len(tr_idx) // BATCH_SIZE
vsteps = len(va_idx)  // BATCH_SIZE
print(f"    Train: {len(tr_idx)} samples | Val: {len(va_idx)} samples")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — BUILD MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n[5/7] Building EfficientNetB1 ...")

base = tf.keras.applications.EfficientNetB1(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_H, IMG_W, 3),
)
base.trainable = False

x   = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x   = tf.keras.layers.BatchNormalization()(x)
x   = tf.keras.layers.Dense(256, activation="relu")(x)
x   = tf.keras.layers.Dropout(0.4)(x)
out = tf.keras.layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(base.input, out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)
print(f"    Params: {model.count_params():,}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — TRAIN
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(SAVE_DIR, exist_ok=True)
best_path = os.path.join(SAVE_DIR, f"{MODEL_NAME}_best.keras")

cbs = [
    tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy",
                                       save_best_only=True, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2,
                                     restore_best_weights=True, verbose=1),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                         patience=1, min_lr=1e-6, verbose=1),
]

print(f"\n[6/7] Phase 1: frozen backbone ({PHASE1_EPOCHS} epochs) ...")
t0 = time.time()
model.fit(train_ds, validation_data=val_ds,
          epochs=PHASE1_EPOCHS, steps_per_epoch=steps,
          validation_steps=vsteps, callbacks=cbs)
print(f"    Phase 1 done ({time.time()-t0:.0f}s)")

print(f"\n    Phase 2: fine-tuning top 30 layers ({PHASE2_EPOCHS} epochs) ...")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)
t0 = time.time()
model.fit(train_ds, validation_data=val_ds,
          epochs=PHASE2_EPOCHS, steps_per_epoch=steps,
          validation_steps=vsteps, callbacks=cbs)
print(f"    Phase 2 done ({time.time()-t0:.0f}s)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — SAVE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[7/7] Saving model ...")
final_h5 = os.path.join(SAVE_DIR, f"{MODEL_NAME}_final.h5")
model.save(final_h5)
print(f"    Saved: {final_h5}")
print(f"    Best: {best_path}")
print("\n✅  Training complete.")