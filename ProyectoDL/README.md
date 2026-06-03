# Proyecto Emociones

Aplicación Flask con Deep Learning para identificar emociones en imágenes faciales:

- `angry`
- `fearful`
- `happy`
- `sad`
- `surprised`

## Estructura

- `app.py`: interfaz web para subir una imagen y ver la predicción.
- `src/train.py`: entrenamiento de una CNN con varias capas.
- `src/predict.py`: carga del modelo e inferencia.
- `src/preprocess.py`: rutas, constantes y carga del dataset.
- `templates/` y `static/`: frontend simple en HTML y CSS.
- `dataset/`: carpetas con imágenes por emoción.

## Dataset esperado

Organiza tus imágenes así:

```text
dataset/
  angry/
  fearful/
  happy/
  sad/
  surprised/
```

Cada carpeta debe contener imágenes de esa clase.

## Uso

1. Activa tu entorno virtual.
2. Instala dependencias con `pip install -r "Proyecto Emociones/requirements.txt"`.
3. Entrena el modelo con `python "Proyecto Emociones/src/train.py"`.
4. Levanta la app con `python "Proyecto Emociones/app.py"`.
5. Abre `http://127.0.0.1:5000/` y sube una imagen.

## Salidas generadas

- Modelo: `models/emotion_cnn.keras`
- Clases: `models/class_names.json`

## Notas

- El entrenamiento está separado en scripts `.py` para que lo ejecutes manualmente.
- El frontend solo permite subir imágenes; no incluye cámara ni automatizaciones extra.
