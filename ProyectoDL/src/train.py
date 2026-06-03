from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

try:
	from src.preprocess import CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, build_datasets, save_class_names
except ModuleNotFoundError:
	from preprocess import CLASS_NAMES_PATH, IMG_SIZE, MODEL_PATH, build_datasets, save_class_names


AUTOTUNE = tf.data.AUTOTUNE
INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 15


def prepare_datasets():
	train_ds, val_ds, class_names = build_datasets()
	train_ds = train_ds.prefetch(AUTOTUNE)
	val_ds = val_ds.prefetch(AUTOTUNE)
	return train_ds, val_ds, class_names


def compute_class_weights(train_ds, num_classes: int) -> dict[int, float]:
	counts = np.zeros(num_classes, dtype=np.int64)
	for _, labels in train_ds.unbatch():
		class_index = int(np.argmax(labels.numpy()))
		counts[class_index] += 1

	if counts.sum() == 0:
		return {index: 1.0 for index in range(num_classes)}

	total = int(counts.sum())
	return {index: float(total / (num_classes * counts[index])) for index in range(num_classes) if counts[index] > 0}


def build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
	inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
	x = tf.keras.layers.RandomFlip("horizontal")(inputs)
	x = tf.keras.layers.RandomRotation(0.08)(x)
	x = tf.keras.layers.RandomTranslation(0.08, 0.08)(x)
	x = tf.keras.layers.RandomZoom(0.12)(x)
	x = tf.keras.layers.RandomContrast(0.12)(x)
	x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)

	base_model = MobileNetV2(include_top=False, weights="imagenet", input_tensor=x)
	base_model.trainable = False

	x = base_model.output
	x = tf.keras.layers.GlobalAveragePooling2D()(x)
	x = tf.keras.layers.Dropout(0.3)(x)
	x = tf.keras.layers.Dense(128, activation="relu")(x)
	x = tf.keras.layers.Dropout(0.4)(x)
	outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

	model = tf.keras.Model(inputs, outputs)
	model.compile(
		optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
		loss="categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model, base_model


def fine_tune_model(model: tf.keras.Model, base_model: tf.keras.Model, unfreeze_from: int = -30) -> tf.keras.Model:
	base_model.trainable = True
	for layer in base_model.layers[:unfreeze_from]:
		layer.trainable = False
	for layer in base_model.layers[unfreeze_from:]:
		layer.trainable = True

	model.compile(
		optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
		loss="categorical_crossentropy",
		metrics=["accuracy"],
	)
	return model


def train_and_save_model() -> None:
	train_ds, val_ds, class_names = prepare_datasets()
	num_classes = len(class_names)
	model, base_model = build_model(num_classes)
	class_weight = compute_class_weights(train_ds, num_classes)

	callbacks = [
		tf.keras.callbacks.ModelCheckpoint(
			filepath=str(MODEL_PATH),
			monitor="val_loss",
			save_best_only=True,
			save_weights_only=False,
		),
		tf.keras.callbacks.ReduceLROnPlateau(
			monitor="val_loss",
			factor=0.5,
			patience=3,
			min_lr=1e-6,
		),
	]

	print("=== Entrenando MobileNetV2 para emociones en RGB ===")
	history_initial = model.fit(
		train_ds,
		validation_data=val_ds,
		epochs=INITIAL_EPOCHS,
		callbacks=callbacks,
		class_weight=class_weight,
	)

	model = fine_tune_model(model, base_model)
	print("=== Fine-tuning de las capas superiores ===")
	history_fine = model.fit(
		train_ds,
		validation_data=val_ds,
		epochs=FINE_TUNE_EPOCHS,
		callbacks=callbacks,
		class_weight=class_weight,
	)

	best_model = tf.keras.models.load_model(MODEL_PATH)
	val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=0)
	MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
	best_model.save(MODEL_PATH)
	save_class_names(class_names)

	total_epochs = len(history_initial.history["loss"]) + len(history_fine.history["loss"])
	print(f"Clases: {class_names}")
	print(f"Modelo guardado en: {MODEL_PATH}")
	print(f"Archivo de clases: {CLASS_NAMES_PATH}")
	print(f"Validación - loss: {val_loss:.4f} | accuracy: {val_accuracy:.4f}")
	print(f"Épocas ejecutadas: {total_epochs}")


if __name__ == "__main__":
	train_and_save_model()
