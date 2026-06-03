from __future__ import annotations

from io import BytesIO

import numpy as np
import tensorflow as tf
from PIL import Image

try:
	from src.preprocess import IMG_SIZE, MODEL_PATH, load_class_names
except ModuleNotFoundError:
	from preprocess import IMG_SIZE, MODEL_PATH, load_class_names


MODEL = None


def load_model() -> tf.keras.Model:
	global MODEL
	if MODEL is None:
		MODEL = tf.keras.models.load_model(MODEL_PATH)
	return MODEL


def _prepare_image(image_bytes: bytes) -> np.ndarray:
	image = Image.open(BytesIO(image_bytes)).convert("RGB")
	image = image.resize(IMG_SIZE)
	array = tf.keras.utils.img_to_array(image)
	array = np.expand_dims(array, axis=0)
	return array


def predict_emotion_with_proba(image_bytes: bytes) -> tuple[str, float, list[tuple[str, float]]]:
	class_names = load_class_names()
	model = load_model()
	prepared = _prepare_image(image_bytes)
	predictions = model.predict(prepared, verbose=0)[0]
	best_index = int(np.argmax(predictions))
	best_label = class_names[best_index]
	best_probability = float(predictions[best_index])
	top_indexes = np.argsort(predictions)[::-1][:3]
	top_predictions = [(class_names[index], float(predictions[index])) for index in top_indexes]
	return best_label, best_probability, top_predictions
