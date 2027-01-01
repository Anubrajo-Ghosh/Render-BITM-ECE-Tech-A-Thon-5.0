import os
import io
import datetime
import sqlite3
import uuid

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB upload limit


@app.errorhandler(413)
def file_too_large(e):
    return jsonify({"error": "File too large. Please upload an image under 8 MB."}), 413

# ---------------------------------------------------------
# Config / constants
# ---------------------------------------------------------
DB_PATH = "history.db"
LOW_CONFIDENCE = 70  # percent; not tuned on field photos
torch.set_num_threads(1)  # small servers
MODEL_PATH = "crop_disease_model.pth"

CLASSES = ['Potato Early Blight', 'Potato Late Blight', 'Potato Healthy']

SEVERITY = {
    'Potato Early Blight': {'level': 'Moderate Alert', 'code': 'moderate'},
    'Potato Late Blight': {'level': 'Critical Action Required', 'code': 'critical'},
    'Potato Healthy': {'level': 'Healthy / Low Risk', 'code': 'healthy'},
}

REMEDIES = {
    "en": {
        'Potato Early Blight': 'Apply copper-based fungicides. Prune affected bottom leaves to improve airflow.',
        'Potato Late Blight': 'Apply systemic fungicides immediately. Avoid overhead watering and ensure drainage.',
        'Potato Healthy': 'Plant is healthy! Maintain regular watering and monitor periodically.',
    },
    "hi": {
        'Potato Early Blight': 'कॉपर-आधारित कवकनाशी का प्रयोग करें। हवा का प्रवाह सुधारने के लिए निचले पत्तों को काट दें।',
        'Potato Late Blight': 'तुरंत सिस्टमिक कवकनाशी का छिड़काव करें। ऊपर से सिंचाई करने से बचें।',
        'Potato Healthy': 'पौधा पूरी तरह स्वस्थ है! नियमित सिंचाई बनाए रखें।',
    },
    "bn": {
        'Potato Early Blight': 'কপার-ভিত্তিক ছত্রাকনাশক প্রয়োগ করুন। বায়ু চলাচল বাড়াতে আক্রান্ত নিচের পাতা ছেঁটে ফেলুন।',
        'Potato Late Blight': 'অবিলম্বে সিস্টেমিক ছত্রাকনাশক প্রয়োগ করুন। ওপর থেকে জল দেওয়া এড়িয়ে চলুন এবং জল নিকাশি নিশ্চিত করুন।',
        'Potato Healthy': 'গাছটি সুস্থ! নিয়মিত জল দিন এবং মাঝে মাঝে পর্যবেক্ষণ করুন।',
    },
}

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ---------------------------------------------------------
# DB helpers
# ---------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            visitor TEXT,
            filename TEXT,
            result TEXT,
            confidence TEXT,
            timestamp TEXT
        )
    """)
    if "visitor" not in [c[1] for c in conn.execute("PRAGMA table_info(history)")]:
        conn.execute("ALTER TABLE history ADD COLUMN visitor TEXT")
    conn.commit()
    conn.close()


def visitor_id():
    return request.cookies.get("visitor", "")


init_db()  # ensure the history table exists whether run directly or via a WSGI server (gunicorn)


def log_prediction(filename, result, confidence):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO history (visitor, filename, result, confidence, timestamp) VALUES (?, ?, ?, ?, ?)",
        (visitor_id(), filename, result, confidence, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    conn.commit()
    conn.close()


def get_history(limit=25):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT filename, result, confidence, timestamp FROM history WHERE visitor = ? ORDER BY id DESC LIMIT ?",
        (visitor_id(), limit),
    ).fetchall()
    conn.close()
    return [
        {"filename": r[0], "result": r[1], "confidence": r[2], "timestamp": r[3]}
        for r in rows
    ]


def clear_history():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM history WHERE visitor = ?", (visitor_id(),))
    conn.commit()
    conn.close()


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
_model = None


def get_model():
    global _model
    if _model is None:
        m = models.mobilenet_v2()
        m.classifier[1] = nn.Linear(m.last_channel, len(CLASSES))
        m.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
        m.eval()
        _model = m
    return _model


# ---------------------------------------------------------
# Routes
# ---------------------------------------------------------
@app.route("/")
def index():
    response = app.make_response(render_template("index.html"))
    if not visitor_id():
        response.set_cookie("visitor", uuid.uuid4().hex, max_age=31536000, httponly=True, samesite="Lax")
    return response


@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    try:
        model = get_model()
    except Exception:
        return jsonify({"error": "Model file not found on server. Place crop_disease_model.pth in the project root."}), 500

    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(file.read()))).convert("RGB")
        tensor_img = TRANSFORM(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor_img)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        top_prob, top_cat = torch.topk(probabilities, k=min(3, len(CLASSES)))
        top_class = CLASSES[top_cat[0]]
        confidence = top_prob[0].item() * 100

        top3 = [
            {"label": CLASSES[top_cat[i]], "confidence": round(top_prob[i].item() * 100, 1)}
            for i in range(len(top_prob))
        ]

        sev = SEVERITY.get(top_class, {"level": "Unknown", "code": "unknown"})

        log_prediction(file.filename, top_class, f"{confidence:.1f}%")

        return jsonify({
            "label": top_class,
            "confidence": round(confidence, 1),
            "low_confidence": confidence < LOW_CONFIDENCE,
            "severity": sev,
            "top3": top3,
            "remedy": {
                "en": REMEDIES["en"].get(top_class, "No tip available."),
                "hi": REMEDIES["hi"].get(top_class, "कोई सुझाव उपलब्ध नहीं है।"),
                "bn": REMEDIES["bn"][top_class],
            },
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": file.filename,
        })
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Couldn't analyze this image. Upload a valid JPG or PNG leaf photo."}), 400


@app.route("/api/history", methods=["GET"])
def history():
    return jsonify(get_history())


@app.route("/api/history/clear", methods=["POST"])
def history_clear():
    clear_history()
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
