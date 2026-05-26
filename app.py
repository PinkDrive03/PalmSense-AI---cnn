import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets" / "palm_personality_ai_assets" / "content"

MODEL_PATH = ASSET_DIR / "palm_personality_model.keras"
CLASS_PATH = ASSET_DIR / "class_names.json"
INFO_PATH = ASSET_DIR / "personality_map.json"

IMG_SIZE = (224, 224)
MIN_CONFIDENCE = 0.55
MIN_MARGIN = 0.10

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)

with open(INFO_PATH, "r", encoding="utf-8") as f:
    personality_map = json.load(f)

print("Model loaded.")
print("Class names:", class_names)


def convert_base64_to_image(data_url):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]

    image_bytes = base64.b64decode(data_url)
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)

    img_array = tf.keras.utils.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    try:
        if request.method == "OPTIONS":
            return ("", 204)

        data = request.get_json()

        if not data or "image" not in data:
            return jsonify({
                "success": False,
                "message": "Không nhận được ảnh từ camera."
            }), 400

        img_array = convert_base64_to_image(data["image"])
        preds = model.predict(img_array, verbose=0)[0]

        best_idx = int(np.argmax(preds))
        class_key = class_names[best_idx]
        confidence = float(preds[best_idx])

        all_scores = {}
        for i, score in enumerate(preds):
            key = class_names[i]
            name = personality_map[key]["name"]
            all_scores[name] = round(float(score) * 100, 2)

        sorted_scores = np.sort(preds)
        top_1 = float(sorted_scores[-1])
        top_2 = float(sorted_scores[-2]) if len(sorted_scores) > 1 else 0.0

        if top_1 < MIN_CONFIDENCE or (top_1 - top_2) < MIN_MARGIN:
            return jsonify({
                "success": False,
                "message": "Chưa nhận diện rõ lòng bàn tay. Hãy đưa lòng bàn tay vào giữa khung và quét lại.",
                "confidence": round(top_1 * 100, 2),
                "all_scores": all_scores
            }), 422

        result = {
            "success": True,
            "class_key": class_key,
            "personality_name": personality_map[class_key]["name"],
            "description": personality_map[class_key]["description"],
            "confidence": round(confidence * 100, 2),
            "all_scores": all_scores
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
