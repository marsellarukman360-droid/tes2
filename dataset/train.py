
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# Lokasi dataset
DATASET_DIR = Path("dataset")

# Membaca dataset dan membaginya menjadi data latih
# dan validasi
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# Nama kelas dibaca otomatis dari folder
class_names = train_ds.class_names
print("Kelas dataset:", class_names)

# Normalisasi gambar
normalization = layers.Rescaling(1.0 / 255)

# Membangun model CNN
model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    normalization,
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Melatih model
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Menyimpan model yang sudah dilatih
Path("model").mkdir(exist_ok=True)
model.save("model/model_daun_sirih.keras")

print("Model berhasil disimpan.")
