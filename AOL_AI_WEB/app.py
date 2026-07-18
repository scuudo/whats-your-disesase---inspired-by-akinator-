from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session
)
import joblib
import numpy as np
import json

app = Flask(__name__)
app.secret_key = "SECRET_KEY_GANTI_SENDIRI"

# LOAD MODEL & DATA
tree_model = joblib.load("decision_tree.pkl")
xgb_model = joblib.load("xgb_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_names = joblib.load("daftar_gejala.pkl")

# Load daftar gejala
with open("gejala_indonesia.json", "r", encoding="utf-8") as f:
    GEJALA_ID = json.load(f)

# Load deskripsi dan saran penyakit
with open("description.json", "r", encoding="utf-8") as f:
    PENJELASAN_PENYAKIT = json.load(f)

tree = tree_model.tree_
# cek apakah node 
def is_leaf(node_id):
    return (
        tree.children_left[node_id] == tree.children_right[node_id]
    )
# ubah nama gejala ke bahasa indonesia
def get_question(node_id):
    feature_idx = tree.feature[node_id]
    feature_name = feature_names[feature_idx]
    return GEJALA_ID.get(feature_name, feature_name)

# ROUTE

@app.route("/")
def index():
    session.clear()
    session["node"] = 0
    session["answers"] = {}
    return render_template("index.html")

@app.route("/start")
def start():
    session.clear()
    session["node"] = 0
    session["answers"] = {}
    return redirect(url_for("question"))

@app.route("/question")
def question():
    node = session.get("node", 0)
    if is_leaf(node):
        return redirect(url_for("result"))

    question_text = get_question(node)
    return render_template("question.html", question=question_text)

@app.route("/answer", methods=["POST"])
def answer():
    node = session.get("node", 0)
    answers = session.get("answers", {})
    choice = request.form.get("choice")
    feature_idx = tree.feature[node]
    feature_name = feature_names[feature_idx]

    if choice == "yes":
        answers[feature_name] = 1
        node = tree.children_right[node]
    else:
        answers[feature_name] = 0
        node = tree.children_left[node]

    session["answers"] = answers
    session["node"] = int(node)

    if is_leaf(node):
        return redirect(url_for("result"))

    return redirect(url_for("question"))

@app.route("/result")
def result():
    answers = session.get("answers", {})
    x = []
    
    for feature in feature_names:
        x.append(answers.get(feature, 0))
    x = np.array([x])

    probabilities = xgb_model.predict_proba(x)[0]
    top_indices = np.argsort(probabilities)[::-1][:10]
    hasil = []

    for idx in top_indices:
        disease = label_encoder.inverse_transform([idx])[0]
        hasil.append({
            "disease": disease,
            "probability": round(float(probabilities[idx]) * 100, 2)
        })

    top_disease = hasil[0]["disease"]
    
    info_penyakit = PENJELASAN_PENYAKIT.get(top_disease, {
        "deskripsi": "Deskripsi penyakit belum tersedia di dalam sistem.",
        "saran": "Harap konsultasikan lebih lanjut dengan tenaga medis profesional."
    })

    return render_template(
        "result.html",
        hasil=hasil,
        top_disease=top_disease,
        info_penyakit=info_penyakit
    )

if __name__ == "__main__":
    app.run(debug=True)