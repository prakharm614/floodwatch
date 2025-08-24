from __future__ import annotations
import os
from flask import Flask, request, jsonify, render_template
from model_utils import (
    APP_NAME,
    MODEL_PATH,
    FEATURES,
    ensure_model,
    predict_payload,
    train_from_csv,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB uploads

# Load or initialize a model on startup
model = ensure_model()


@app.get("/")
def home():
    return render_template("index.html", app_name=APP_NAME, features=FEATURES)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "app": APP_NAME, "model": os.path.exists(MODEL_PATH)})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) if request.is_json else request.form.to_dict()
    result = predict_payload(model, data or {})
    return jsonify(result), (200 if result.get("ok") else 400)


@app.post("/api/train")
def api_train():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file part 'file' in request."}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"ok": False, "error": "No selected file."}), 400
    try:
        content = f.read().decode("utf-8", errors="ignore")
        result = train_from_csv(MODEL_PATH, content)
        if result.get("ok"):
            global model
            model = ensure_model()  # reload the freshly saved model
        return jsonify(result), (200 if result.get("ok") else 400)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)




    


# cd floodwatch
# python -m venv .venv
# # Windows: .venv\Scripts\activate
# source .venv/bin/activate
# pip install -r requirements.txt
# python app.py
# # Open http://127.0.0.1:5000

# ### Notes to Modify for Your Real Dataset

# * Keep the **feature names** the same or update `FEATURES` in `model_utils.py` and the HTML form fields accordingly.
# * If you add location (lat/lon, basin), include those as inputs and features; retrain the model.
# * For production, turn off `debug=True` and consider Docker + Gunicorn.