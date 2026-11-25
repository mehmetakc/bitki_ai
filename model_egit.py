import json
import os
import tensorflow as tf
from tensorflow.keras import layers, models

from tensorflow.keras.applications import MobileNetV2

# 1. Ayarlar
VERI_DIZINI = "secili_veri"  # Seçtiğin 16 klasörün olduğu ana klasör
IMG_BOYUT = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12

print("Veri seti yükleniyor...")

# Eğitim (%80) ve Doğrulama (%20) setlerini oluştur
train_ds = tf.keras.utils.image_dataset_from_directory(
    VERI_DIZINI,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_BOYUT,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    VERI_DIZINI,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_BOYUT,
    batch_size=BATCH_SIZE,
)

sinif_isimleri = train_ds.class_names
print(f"Toplam {len(sinif_isimleri)} sınıf bulundu:", sinif_isimleri)

# Sınıf isimlerini JSON olarak kaydet (Streamlit arayüzünde kullanacağız)
with open("siniflar.json", "w", encoding="utf-8") as f:
  json.dump(sinif_isimleri, f, ensure_ascii=False, indent=2)

# Performans optimizasyonu (Önbellekleme ve Prefetch)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 2. Veri Çoğaltma (Data Augmentation) - Aşırı öğrenmeyi (Overfitting) engeller
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.15),
])

# 3. MobileNetV2 Tabanlı Transfer Learning Modeli
base_model = MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights="imagenet"
)
base_model.trainable = False  # Önce temel katmanları donduruyoruz

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
# Lambda katmanı yerine doğrudan Rescaling kullanıyoruz (Sürüm hatası çıkmasın diye)
x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(sinif_isimleri), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# En iyi doğruluk veren modeli otomatik kaydet
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "bitki_hastalik_v2.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1,
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=3, restore_best_weights=True
)

# 4. Eğitimi Başlat
print("Eğitim başlıyor...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop],
)

print("Eğitim tamamlandı! 'bitki_hastalik_v2.keras' ve 'siniflar.json' hazır.")