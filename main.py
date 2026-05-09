from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
import base64
import cv2

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model(
    "waste_classifier_exp4.keras",
    custom_objects={'preprocess_input': preprocess_input}
)

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic']
IMG_SIZE = (224, 224)

CLASS_INFO = {
    'cardboard': {'emoji': '📦', 'color': '#8B6914', 'tip': 'Flatten and recycle!'},
    'glass':     {'emoji': '🍶', 'color': '#4A90D9', 'tip': 'Rinse before recycling!'},
    'metal':     {'emoji': '🥫', 'color': '#7B7B7B', 'tip': 'Recyclable at most centers!'},
    'paper':     {'emoji': '📄', 'color': '#5BA85A', 'tip': 'Keep dry for recycling!'},
    'plastic':   {'emoji': '🧴', 'color': '#E8734A', 'tip': 'Check the recycling number!'},
}

class ImageData(BaseModel):
    image: str

@app.get("/")
def root():
    return {"status": "Waste Classifier API running"}

@app.post("/predict")
def predict(data: ImageData):
    img_bytes = base64.b64decode(data.image.split(",")[-1])
    img_array = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img, IMG_SIZE)
    img_input = np.expand_dims(img_resized, axis=0)
    img_input = preprocess_input(img_input.astype(np.float32))

    preds = model.predict(img_input, verbose=0)
    scores = preds[0].tolist()

    top_idx = int(np.argmax(scores))
    top_class = CLASS_NAMES[top_idx]
    confidence = round(scores[top_idx] * 100, 1)

    return {
        "prediction": top_class,
        "confidence": confidence,
        "emoji": CLASS_INFO[top_class]['emoji'],
        "color": CLASS_INFO[top_class]['color'],
        "tip": CLASS_INFO[top_class]['tip'],
        "all_scores": {CLASS_NAMES[i]: round(scores[i] * 100, 1) for i in range(len(CLASS_NAMES))}
    }