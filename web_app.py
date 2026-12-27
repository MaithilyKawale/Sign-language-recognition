"""Local browser interface for the Sign Language Recognition project."""
from pathlib import Path
from collections import deque
import base64
import cv2
import joblib
import numpy as np
import mediapipe as mp
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from utils import extract_features, stable_prediction

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
app = FastAPI(title="Signa — Sign Language Studio")
app.mount("/static", StaticFiles(directory=WEB), name="static")
static_model = None
dynamic_model = None
dynamic_labels = None
sequence = deque(maxlen=30)
frame_counter = 0
holistic = mp.solutions.holistic.Holistic(
    static_image_mode=True, model_complexity=0,
    min_detection_confidence=0.5
)

@app.on_event("startup")
def load_models():
    global static_model, dynamic_model, dynamic_labels
    p = ROOT / "models" / "static.joblib"
    if p.exists():
        try: static_model = joblib.load(p)
        except Exception as exc: print(f"[model] Static model unavailable: {exc}")
    p = ROOT / "models" / "dynamic.keras"
    labels = ROOT / "models" / "dynamic_labels.npy"
    if p.exists() and labels.exists():
        try:
            import tensorflow as tf
            dynamic_model = tf.keras.models.load_model(p)
            dynamic_labels = np.load(labels, allow_pickle=False)
        except Exception as exc: print(f"[model] Dynamic model unavailable: {exc}")

@app.get("/")
def home():
    return FileResponse(WEB / "index.html")

@app.get("/styles.css")
def styles():
    return FileResponse(WEB / "styles.css", media_type="text/css")

@app.get("/app.js")
def script():
    return FileResponse(WEB / "app.js", media_type="application/javascript")

@app.get("/api/health")
def health():
    return {"static_model": static_model is not None, "dynamic_model": dynamic_model is not None}

class ImagePayload(BaseModel):
    image: str

@app.post("/api/predict")
def predict(payload: ImagePayload):
    try:
        encoded = payload.image.split(",", 1)[-1]
        raw = base64.b64decode(encoded, validate=True)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None: raise ValueError("The uploaded image could not be decoded.")
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        result = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        features, quality = extract_features(result)
        global frame_counter
        if quality < 0.25:
            sequence.clear()
            return {"label": None, "confidence": 0, "quality": quality,
                    "message": "No clear hand detected. Try better lighting and framing."}
        sequence.append(features)
        frame_counter += 1
        if dynamic_model is not None and len(sequence) == 30 and frame_counter % 3 == 0:
            probs_d = dynamic_model.predict(np.asarray(sequence, dtype=np.float32)[None, ...], verbose=0)[0]
            di = int(np.argmax(probs_d)); dc = float(probs_d[di])
            if dc >= 0.70:
                return {"label": str(dynamic_labels[di]), "confidence": dc, "quality": quality,
                        "model_type": "Dynamic · LSTM", "message": "Movement sequence recognized"}
        if static_model is None:
            return {"label": None, "confidence": 0, "quality": quality,
                    "model_type": "Dynamic · LSTM" if dynamic_model is not None else "No model",
                    "message": "Dynamic model is warming up (30 frames needed)." if dynamic_model is not None else "No trained model found. Train with train_static.py or train_dynamic.py."}
        probs = static_model["model"].predict_proba(features.reshape(1, -1))[0]
        idx = int(np.argmax(probs)); confidence = float(probs[idx])
        label = str(static_model["encoder"].inverse_transform([idx])[0])
        if confidence < 0.60: label = None
        return {"label": label, "confidence": confidence, "quality": quality,
                "model_type": "Static · Random Forest" + (" + Dynamic LSTM" if dynamic_model is not None else ""),
                "message": "Static sign prediction" if label else ("Collecting movement frames…" if dynamic_model is not None else "Low confidence — try another image.")}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)
