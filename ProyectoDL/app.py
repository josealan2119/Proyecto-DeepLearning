from __future__ import annotations

import base64

from flask import Flask, render_template, request

from src.predict import predict_emotion_with_proba


app = Flask(__name__)


SPANISH_LABELS = {
	"angry": "Enfadado",
	"fearful": "Miedo",
	"happy": "Feliz",
	"sad": "Triste",
	"surprised": "Sorprendido",
}


def _friendly_label(label: str) -> str:
	return SPANISH_LABELS.get(label, label.replace("_", " ").title())


@app.get("/")
def home():
	return render_template("prediccion.html")


@app.route("/predict", methods=["POST"])
def predict():
	image_file = request.files.get("image")
	if image_file is None or image_file.filename == "":
		return render_template("prediccion.html", error="Debes subir una imagen para hacer la predicción.")

	image_bytes = image_file.read()
	if not image_bytes:
		return render_template("prediccion.html", error="La imagen está vacía.")

	try:
		label, confidence, top_predictions = predict_emotion_with_proba(image_bytes)
		preview_image = base64.b64encode(image_bytes).decode("utf-8")
		preview_mime = image_file.mimetype or "image/jpeg"
		return render_template(
			"prediccion.html",
			result=_friendly_label(label),
			confidence=f"{confidence * 100:.1f}%",
			top_predictions=[(_friendly_label(name), f"{prob * 100:.1f}%") for name, prob in top_predictions],
			preview_image=preview_image,
			preview_mime=preview_mime,
		)
	except Exception as exc:
		return render_template("prediccion.html", error=f"No se pudo procesar la imagen: {exc}")


if __name__ == "__main__":
	app.run(debug=True)
