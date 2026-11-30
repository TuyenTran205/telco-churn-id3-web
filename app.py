import io
import os
from typing import Dict, Any

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.model_selection import train_test_split

from id3_engine import (
    information_gain,
    id3,
    predict,
    predict_with_path,
    calculate_metrics,
    tree_stats,
    extract_if_then_rules,
)
from preprocessor import (
    TELCO_FEATURES,
    load_reference_bins,
    normalize_single_sample,
    normalize_telco_dataframe,
    prepare_custom_dataframe,
    build_recommendations,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ID3_PATH = os.path.join(BASE_DIR, "data", "Telco_Churn_ID3_Clean_new.csv")
DATA_READY_PATH = os.path.join(BASE_DIR, "data", "Telco_Churn_Ready_codePyhton.csv")

app = FastAPI(
    title="Telco Churn Prediction — Pure Python ID3",
    description="Ứng dụng Web khai phá dữ liệu dự đoán khách hàng rời bỏ dịch vụ (Nhóm 5 - ĐH Thủy Lợi)",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")


# =====================================================================
# KHỞI TẠO & CACHE MÔ HÌNH ID3 THUẦN KHI SERVER KHỞI ĐỘNG
# =====================================================================
df_clean = pd.read_csv(DATA_ID3_PATH).astype(str)
TARGET_COL = "Churn"
FEATURE_COLS = [c for c in df_clean.columns if c != TARGET_COL]
REF_BINS = load_reference_bins(DATA_READY_PATH)

train_df, test_df = train_test_split(
    df_clean, test_size=0.3, random_state=42, stratify=df_clean[TARGET_COL]
)
MAJORITY_TRAIN = str(train_df[TARGET_COL].mode()[0])

# Xếp hạng Information Gain tại nút gốc trên tập Train (70%)
ROOT_IG_RANKING = sorted(
    [
        {"feature": feat, "ig": round(information_gain(train_df, feat, TARGET_COL), 5)}
        for feat in FEATURE_COLS
    ],
    key=lambda x: x["ig"],
    reverse=True,
)

TREE_CACHE: Dict[int, Dict[str, Any]] = {}


def get_or_train_tree(max_depth: int = 4) -> Dict[str, Any]:
    depth_clamped = max(1, min(8, int(max_depth)))
    if depth_clamped not in TREE_CACHE:
        tree_obj = id3(
            train_df,
            FEATURE_COLS,
            target=TARGET_COL,
            parent_majority=MAJORITY_TRAIN,
            max_depth=depth_clamped,
        )
        y_true = test_df[TARGET_COL].tolist()
        y_pred = predict(tree_obj, test_df, default_class=MAJORITY_TRAIN)
        acc, cm, report = calculate_metrics(y_true, y_pred, labels=["No", "Yes"])
        TREE_CACHE[depth_clamped] = {
            "max_depth": depth_clamped,
            "tree": tree_obj,
            "stats": tree_stats(tree_obj),
            "rules": extract_if_then_rules(tree_obj, limit=35),
            "accuracy": round(acc * 100, 2),
            "confusion_matrix": cm,
            "report": report,
        }
    return TREE_CACHE[depth_clamped]


# Huấn luyện sẵn mô hình mặc định max_depth=4 khớp với ID3.py & Chương IV
DEFAULT_MODEL = get_or_train_tree(4)

# Số liệu đối chuẩn từ Chương III (Weka & ID3 trên cùng tập 7.043 mẫu)
BENCHMARK_COMPARISON = {
    "split_70_30": [
        {"model": "ID3 (Python thuần)", "accuracy": 78.42, "precision_yes": 0.6008, "recall_yes": 0.5579, "f1_yes": 0.5786},
        {"model": "J48 / C4.5 (Weka)", "accuracy": 78.69, "precision_yes": 0.5960, "recall_yes": 0.5370, "f1_yes": 0.5650},
        {"model": "Naïve Bayes (Weka)", "accuracy": 71.56, "precision_yes": 0.4710, "recall_yes": 0.7930, "f1_yes": 0.5910},
        {"model": "KNN / IBk (Weka)", "accuracy": 77.66, "precision_yes": 0.5780, "recall_yes": 0.5060, "f1_yes": 0.5400},
    ],
    "cv_10_fold": [
        {"model": "ID3 (Python thuần)", "accuracy": 78.59, "precision_yes": 0.6162, "recall_yes": 0.5120, "f1_yes": 0.5593},
        {"model": "J48 / C4.5 (Weka)", "accuracy": 77.99, "precision_yes": 0.6060, "recall_yes": 0.4900, "f1_yes": 0.5410},
        {"model": "Naïve Bayes (Weka)", "accuracy": 72.63, "precision_yes": 0.4900, "recall_yes": 0.8010, "f1_yes": 0.6080},
        {"model": "KNN / IBk (Weka)", "accuracy": 77.59, "precision_yes": 0.5990, "recall_yes": 0.4710, "f1_yes": 0.5270},
    ],
}


class CustomerPayload(BaseModel):
    gender: str = "Female"
    SeniorCitizen: str = "No"
    Partner: str = "No"
    Dependents: str = "No"
    tenure: str = "2"
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: str = "95.0"
    TotalCharges: str = "190.0"


# =====================================================================
# ROUTES
# =====================================================================
@app.get("/")
async def home():
    return FileResponse(os.path.join(BASE_DIR, "templates", "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok", "rows": len(df_clean), "features": len(FEATURE_COLS)}


@app.get("/api/overview")
async def api_overview(max_depth: int = 4):
    model_info = get_or_train_tree(max_depth)
    churn_counts = df_clean[TARGET_COL].value_counts().to_dict()
    total_rows = len(df_clean)
    yes_count = int(churn_counts.get("Yes", 0))
    no_count = int(churn_counts.get("No", 0))

    # Tỷ lệ rời mạng theo Contract & OnlineSecurity để vẽ insight nhanh
    contract_rates = []
    for k, grp in df_clean.groupby("Contract"):
        rate = round((grp[TARGET_COL] == "Yes").mean() * 100, 2)
        contract_rates.append({"label": k, "total": len(grp), "churn_rate": rate})

    return {
        "dataset": {
            "total_rows": total_rows,
            "feature_count": len(FEATURE_COLS),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "no_count": no_count,
            "yes_count": yes_count,
            "churn_rate_pct": round(yes_count / total_rows * 100, 2),
        },
        "ig_ranking": ROOT_IG_RANKING,
        "contract_rates": contract_rates,
        "id3_evaluation": {
            "max_depth": model_info["max_depth"],
            "accuracy": model_info["accuracy"],
            "confusion_matrix": model_info["confusion_matrix"],
            "report": model_info["report"],
            "tree_stats": model_info["stats"],
        },
        "benchmark": BENCHMARK_COMPARISON,
        "bin_thresholds": REF_BINS,
    }


@app.get("/api/tree")
async def api_tree(max_depth: int = 4):
    model_info = get_or_train_tree(max_depth)
    return {
        "max_depth": model_info["max_depth"],
        "accuracy": model_info["accuracy"],
        "stats": model_info["stats"],
        "tree": model_info["tree"],
        "rules": model_info["rules"],
    }


@app.post("/api/predict")
async def api_predict(payload: CustomerPayload):
    try:
        normalized = normalize_single_sample(payload.model_dump(), REF_BINS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Giá trị số không hợp lệ: {exc}")

    result = predict_with_path(DEFAULT_MODEL["tree"], normalized, default_class=MAJORITY_TRAIN)
    recs = build_recommendations(normalized, result["path"], result["prediction"])

    return {
        "prediction": result["prediction"],
        "matched_leaf": result["matched_leaf"],
        "normalized_input": normalized,
        "path": result["path"],
        "recommendations": recs,
    }


@app.post("/api/predict-batch")
async def api_predict_batch(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên tệp định dạng .csv")

    raw_bytes = await file.read()
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Kích thước tệp vượt quá giới hạn 10 MB.")

    try:
        df_upload = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc tệp CSV: {exc}")

    try:
        work_df, customer_ids, true_labels = normalize_telco_dataframe(df_upload, REF_BINS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    preds = predict(DEFAULT_MODEL["tree"], work_df, default_class=MAJORITY_TRAIN)

    out_df = df_upload.copy()
    out_df["Predicted_Churn"] = preds

    total = len(preds)
    yes_cnt = sum(1 for p in preds if p == "Yes")
    no_cnt = total - yes_cnt

    eval_summary = None
    if true_labels is not None and set(true_labels).issubset({"No", "Yes"}):
        acc, cm, report = calculate_metrics(true_labels, preds, labels=["No", "Yes"])
        eval_summary = {
            "accuracy": round(acc * 100, 2),
            "confusion_matrix": cm,
            "report": report,
        }

    preview_cols = []
    if customer_ids is not None:
        preview_cols.append("customerID")
    preview_cols.extend(["Contract", "tenure", "InternetService", "OnlineSecurity", "MonthlyCharges"])
    if true_labels is not None:
        preview_cols.append("Churn")
    preview_cols.append("Predicted_Churn")

    preview_df = out_df[[c for c in preview_cols if c in out_df.columns]].head(50)

    return {
        "filename": file.filename,
        "total": total,
        "predicted_yes": yes_cnt,
        "predicted_no": no_cnt,
        "predicted_churn_rate": round(yes_cnt / total * 100, 2) if total > 0 else 0.0,
        "evaluation": eval_summary,
        "preview_columns": list(preview_df.columns),
        "preview_rows": preview_df.fillna("").to_dict(orient="records"),
        "result_csv": out_df.to_csv(index=False),
    }


@app.post("/api/train-custom")
async def api_train_custom(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    drop_cols: str = Form(""),
    max_depth: int = Form(4),
    test_size: float = Form(0.3),
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Vui lòng tải lên tệp định dạng .csv")

    raw_bytes = await file.read()
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Kích thước tệp vượt quá giới hạn 10 MB.")

    try:
        df_raw = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không thể đọc tệp CSV: {exc}")

    if len(df_raw) > 20000:
        raise HTTPException(status_code=400, detail="Chế độ huấn luyện tùy chọn giới hạn tối đa 20.000 dòng.")

    drops = [c.strip() for c in drop_cols.split(",") if c.strip()]
    try:
        work_df, feat_cols, binned_cols = prepare_custom_dataframe(df_raw, target_col.strip(), drops)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    depth_clamped = max(1, min(8, int(max_depth)))
    ts_clamped = max(0.1, min(0.5, float(test_size)))

    labels = sorted(work_df[target_col].unique().tolist())
    strat = work_df[target_col] if work_df[target_col].value_counts().min() >= 2 else None
    c_train, c_test = train_test_split(work_df, test_size=ts_clamped, random_state=42, stratify=strat)

    majority = str(c_train[target_col].mode()[0])
    custom_tree = id3(c_train, feat_cols, target=target_col, parent_majority=majority, max_depth=depth_clamped)

    y_true = c_test[target_col].tolist()
    y_pred = predict(custom_tree, c_test, default_class=majority)
    acc, cm, report = calculate_metrics(y_true, y_pred, labels=labels)

    ig_rank = sorted(
        [{"feature": f, "ig": round(information_gain(c_train, f, target_col), 5)} for f in feat_cols],
        key=lambda x: x["ig"],
        reverse=True,
    )

    return {
        "filename": file.filename,
        "total_rows": len(work_df),
        "train_rows": len(c_train),
        "test_rows": len(c_test),
        "target_col": target_col,
        "labels": labels,
        "binned_numeric_cols": binned_cols,
        "accuracy": round(acc * 100, 2),
        "confusion_matrix": cm,
        "report": report,
        "ig_ranking": ig_rank,
        "tree": custom_tree,
        "tree_stats": tree_stats(custom_tree),
        "rules": extract_if_then_rules(custom_tree, limit=25),
    }
