from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "emotion_cnn.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

IMG_SIZE = (96, 96)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
SEED = 42


def _ensure_dataset_structure() -> None:
	if not DATASET_DIR.exists():
		raise FileNotFoundError(
			f"No existe la carpeta del dataset: {DATASET_DIR}. Crea las subcarpetas angry, fearful, happy, sad y surprised con imágenes."
		)


def build_datasets():
	_ensure_dataset_structure()
	train_ds = tf.keras.utils.image_dataset_from_directory(
		DATASET_DIR,
		validation_split=VALIDATION_SPLIT,
		subset="training",
		seed=SEED,
		image_size=IMG_SIZE,
		batch_size=BATCH_SIZE,
		label_mode="categorical",
		color_mode="rgb",
	)
	val_ds = tf.keras.utils.image_dataset_from_directory(
		DATASET_DIR,
		validation_split=VALIDATION_SPLIT,
		subset="validation",
		seed=SEED,
		image_size=IMG_SIZE,
		batch_size=BATCH_SIZE,
		label_mode="categorical",
		color_mode="rgb",
	)
	class_names = list(train_ds.class_names)
	return train_ds, val_ds, class_names


def save_class_names(class_names: list[str]) -> None:
	MODELS_DIR.mkdir(parents=True, exist_ok=True)
	CLASS_NAMES_PATH.write_text(json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")


def load_class_names() -> list[str]:
	if not CLASS_NAMES_PATH.exists():
		raise FileNotFoundError(
			f"No se encontró {CLASS_NAMES_PATH}. Ejecuta primero el entrenamiento para guardar las clases."
		)
	return json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
