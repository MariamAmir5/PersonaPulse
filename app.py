# -*- coding: utf-8 -*-
"""
PersonaPulse - Offline Local Web UI (Flask)

Loads pre-trained artifacts from Output/models/ and Output/data/ in read-only mode
without retraining or modifying the ML pipeline.
"""

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "Output"
MODELS_DIR = OUTPUT_DIR / "models"
DATA_DIR = OUTPUT_DIR / "data"

RFM_COLS = ["Recency", "Frequency", "Monetary"]
CHURN_COLS = ["Frequency", "Monetary"]

# ---------------------------------------------------------------------------
# Load pre-trained models and static CSV outputs once at startup (read-only)
# ---------------------------------------------------------------------------
rfm_scaler = joblib.load(MODELS_DIR / "rfm_scaler.pkl")
kmeans_model = joblib.load(MODELS_DIR / "kmeans_model.pkl")
knn_model = joblib.load(MODELS_DIR / "knn_model.pkl")
svm_model = joblib.load(MODELS_DIR / "svm_model.pkl")

segments_df = pd.read_csv(DATA_DIR / "final_customer_segments.csv")
segment_summary_df = pd.read_csv(DATA_DIR / "segment_summary.csv")
model_comparison_df = pd.read_csv(DATA_DIR / "model_comparison.csv")

# Derive Cluster -> (Segment, Recommendation) dynamically from final_customer_segments.csv
cluster_lookup = (
    segments_df.groupby("Cluster")[["Segment", "Recommendation"]]
    .first()
    .to_dict("index")
)
segment_to_cluster = {
    info["Segment"]: int(cid) for cid, info in cluster_lookup.items()
}
segment_to_rec = {
    info["Segment"]: str(info["Recommendation"]) for info in cluster_lookup.values()
}

# Precompute overview payload once (read-only)
total_customers = int(len(segments_df))
churn_proxy_count = int((segments_df["Recency"] > 90).sum())
churn_proxy_rate = round(churn_proxy_count / max(total_customers, 1) * 100.0, 2)

best_model_row = model_comparison_df.sort_values(
    by=["Macro F1", "Accuracy"], ascending=False
).iloc[0]

segment_order = [
    "Champions",
    "Recent Customers",
    "Mid-Value Customers",
    "At-Risk Customers",
]
summary_rows = []
for seg_name in segment_order:
    match = segment_summary_df[segment_summary_df["Segment"] == seg_name]
    if match.empty:
        continue
    row = match.iloc[0]
    summary_rows.append(
        {
            "cluster_id": segment_to_cluster.get(seg_name, -1),
            "segment": seg_name,
            "avg_recency": round(float(row["Recency"]), 2),
            "avg_frequency": round(float(row["Frequency"]), 2),
            "avg_monetary": round(float(row["Monetary"]), 2),
            "customer_count": int(row["Customer Count"]),
            "percentage": round(float(row["Percentage"]), 2),
            "recommendation": segment_to_rec.get(seg_name, ""),
        }
    )

# Include any unexpected segment names not in segment_order
seen_segments = {item["segment"] for item in summary_rows}
for _, row in segment_summary_df.iterrows():
    seg_name = str(row["Segment"])
    if seg_name not in seen_segments:
        summary_rows.append(
            {
                "cluster_id": segment_to_cluster.get(seg_name, -1),
                "segment": seg_name,
                "avg_recency": round(float(row["Recency"]), 2),
                "avg_frequency": round(float(row["Frequency"]), 2),
                "avg_monetary": round(float(row["Monetary"]), 2),
                "customer_count": int(row["Customer Count"]),
                "percentage": round(float(row["Percentage"]), 2),
                "recommendation": segment_to_rec.get(seg_name, ""),
            }
        )

model_rows = []
for _, row in model_comparison_df.iterrows():
    model_rows.append(
        {
            "model": str(row["Model"]),
            "train_accuracy": round(float(row["Train Accuracy"]), 4),
            "test_accuracy": round(float(row["Accuracy"]), 4),
            "cv_mean": round(float(row["CV Accuracy Mean"]), 4),
            "cv_std": round(float(row["CV Accuracy Std"]), 4),
            "macro_f1": round(float(row["Macro F1"]), 4),
            "precision": round(float(row["Precision"]), 4),
            "recall": round(float(row["Recall"]), 4),
            "f1_score": round(float(row["F1 Score"]), 4),
        }
    )

rfm_ranges = {
    col: {
        "min": round(float(segments_df[col].min()), 2),
        "median": round(float(segments_df[col].median()), 2),
        "max": round(float(segments_df[col].max()), 2),
    }
    for col in RFM_COLS
}

DEMO_PRESETS = [
    {
        "id": "vip_champion",
        "label": "VIP Champion",
        "description": "Recent purchase, high order frequency, strong spend",
        "recency": 4,
        "frequency": 95,
        "monetary": 2200.0,
    },
    {
        "id": "at_risk_buyer",
        "label": "At-Risk Buyer",
        "description": "Long gap since last order, low frequency and spend",
        "recency": 240,
        "frequency": 8,
        "monetary": 190.0,
    },
    {
        "id": "mid_value_regular",
        "label": "Mid-Value Regular",
        "description": "Moderate recency, steady frequency, mid-tier spend",
        "recency": 150,
        "frequency": 35,
        "monetary": 620.0,
    },
]

# Pre-serialize customer records for fast client-side exploration
customers_records = [
    {
        "customer_id": int(row["CustomerID"]),
        "recency": round(float(row["Recency"]), 2),
        "frequency": round(float(row["Frequency"]), 2),
        "monetary": round(float(row["Monetary"]), 2),
        "cluster": int(row["Cluster"]),
        "segment": str(row["Segment"]),
        "recommendation": str(row["Recommendation"]),
    }
    for _, row in segments_df.iterrows()
]

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))


def _parse_non_negative_number(payload: dict, field_name: str):
    """Parse and validate a non-negative finite float from request JSON."""
    raw = payload.get(field_name)
    if raw is None:
        raw = payload.get(field_name.capitalize())
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"'{field_name}' is required and must be a number >= 0.")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{field_name}' must be a valid number.") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"'{field_name}' must be a finite number >= 0.")
    return value


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/overview", methods=["GET"])
def api_overview():
    return jsonify(
        {
            "kpis": {
                "total_customers": total_customers,
                "churn_proxy_count": churn_proxy_count,
                "churn_proxy_rate": churn_proxy_rate,
                "avg_monetary": round(float(segments_df["Monetary"].mean()), 2),
                "median_monetary": round(float(segments_df["Monetary"].median()), 2),
                "avg_recency": round(float(segments_df["Recency"].mean()), 1),
                "avg_frequency": round(float(segments_df["Frequency"].mean()), 1),
                "best_model": str(best_model_row["Model"]),
                "best_test_accuracy": round(float(best_model_row["Accuracy"]), 4),
                "best_macro_f1": round(float(best_model_row["Macro F1"]), 4),
                "best_cv_mean": round(float(best_model_row["CV Accuracy Mean"]), 4),
                "best_cv_std": round(float(best_model_row["CV Accuracy Std"]), 4),
            },
            "segments": summary_rows,
            "models": model_rows,
            "rfm_ranges": rfm_ranges,
            "presets": DEMO_PRESETS,
        }
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        recency = _parse_non_negative_number(payload, "recency")
        frequency = _parse_non_negative_number(payload, "frequency")
        monetary = _parse_non_negative_number(payload, "monetary")
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    # 1. Customer Segmentation (RFM -> log1p -> rfm_scaler -> kmeans)
    rfm_df = pd.DataFrame([[recency, frequency, monetary]], columns=RFM_COLS)
    rfm_log = np.log1p(rfm_df.clip(lower=0))
    rfm_scaled = pd.DataFrame(rfm_scaler.transform(rfm_log), columns=RFM_COLS)
    cluster_id = int(kmeans_model.predict(rfm_scaled)[0])

    cluster_info = cluster_lookup.get(
        cluster_id,
        {"Segment": f"Cluster {cluster_id}", "Recommendation": "No recommendation available."},
    )

    # 2. Churn Prediction (strictly ['Frequency', 'Monetary'] — zero Recency leakage)
    fm_df = pd.DataFrame([[frequency, monetary]], columns=CHURN_COLS)

    knn_pred = int(knn_model.predict(fm_df)[0])
    knn_proba_churn = float(knn_model.predict_proba(fm_df)[0][1])

    svm_pred = int(svm_model.predict(fm_df)[0])
    svm_margin = float(svm_model.decision_function(fm_df)[0])

    models_agree = knn_pred == svm_pred
    if models_agree:
        consensus = "High Churn Risk" if knn_pred == 1 else "Low Churn Risk (Active)"
    else:
        consensus = "Models Diverge — Review Customer"

    return jsonify(
        {
            "inputs": {
                "recency": recency,
                "frequency": frequency,
                "monetary": monetary,
            },
            "segmentation": {
                "cluster_id": cluster_id,
                "segment": str(cluster_info["Segment"]),
                "recommendation": str(cluster_info["Recommendation"]),
                "features_used": RFM_COLS,
            },
            "churn": {
                "features_used": CHURN_COLS,
                "knn": {
                    "prediction": knn_pred,
                    "label": "Churn Risk" if knn_pred == 1 else "Active",
                    "churn_probability": round(knn_proba_churn, 4),
                    "churn_probability_pct": round(knn_proba_churn * 100.0, 1),
                },
                "svm": {
                    "prediction": svm_pred,
                    "label": "Churn Risk" if svm_pred == 1 else "Active",
                    "margin_score": round(svm_margin, 4),
                },
                "models_agree": models_agree,
                "consensus": consensus,
            },
        }
    )


@app.route("/api/customers", methods=["GET"])
def api_customers():
    segment_filter = request.args.get("segment", "").strip()
    search_query = request.args.get("search", "").strip()

    rows = customers_records
    if segment_filter and segment_filter.lower() != "all":
        rows = [r for r in rows if r["segment"] == segment_filter]
    if search_query:
        rows = [r for r in rows if search_query in str(r["customer_id"])]

    return jsonify({"total": len(rows), "customers": rows})


@app.route("/assets/model_comparison_chart.png", methods=["GET"])
def model_comparison_chart():
    return send_from_directory(str(OUTPUT_DIR), "model_comparison_chart.png")


if __name__ == "__main__":
    print("=" * 60)
    print("PersonaPulse Local UI (Offline Mode)")
    print("Open in your browser: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=False)
