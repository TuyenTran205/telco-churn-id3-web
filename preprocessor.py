import os
import numpy as np
import pandas as pd


TELCO_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

TENURE_LABELS = {"Short_Term", "Mid_Term", "Long_Term"}
CHARGE_LABELS = {"Low", "Medium", "High"}


def load_reference_bins(ready_csv_path):
    """
    Tính chính xác các ngưỡng phân vị từ Telco_Churn_Ready_codePyhton.csv
    để khớp 100% logic qcut(q=3) trong data.py.
    """
    if not os.path.exists(ready_csv_path):
        # Fallback chính xác từ kết quả thực nghiệm của data.py
        return {
            "MonthlyCharges": [18.25, 50.40, 83.90, 118.75],
            "TotalCharges": [0.0, 674.55, 2730.85, 8684.80],
            "TotalCharges_mean": 2279.7343,
        }

    df_num = pd.read_csv(ready_csv_path)
    _, mc_bins = pd.qcut(df_num["MonthlyCharges"], q=3, labels=["Low", "Medium", "High"], retbins=True)
    _, tc_bins = pd.qcut(df_num["TotalCharges"], q=3, labels=["Low", "Medium", "High"], retbins=True)
    return {
        "MonthlyCharges": [float(x) for x in mc_bins],
        "TotalCharges": [float(x) for x in tc_bins],
        "TotalCharges_mean": float(df_num["TotalCharges"].mean()),
    }


def _bin_tenure(val):
    s = str(val).strip()
    if s in TENURE_LABELS:
        return s
    num = float(s)
    if num <= 12:
        return "Short_Term"
    if num <= 48:
        return "Mid_Term"
    return "Long_Term"


def _bin_charge(val, edges, default_val=0.0):
    s = str(val).strip()
    if s in CHARGE_LABELS:
        return s
    if s == "" or s.lower() in {"nan", "none", "null", "?"}:
        num = default_val
    else:
        num = float(s)
    # edges = [min, q1/3, q2/3, max]
    if num <= edges[1]:
        return "Low"
    if num <= edges[2]:
        return "Medium"
    return "High"


def _normalize_senior(val):
    s = str(val).strip()
    if s in {"Yes", "1", "1.0", "True", "true"}:
        return "Yes"
    if s in {"No", "0", "0.0", "False", "false"}:
        return "No"
    return s


def normalize_single_sample(payload: dict, ref_bins: dict) -> dict:
    """Chuẩn hóa 1 bản ghi khách hàng từ Form (nhận cả số thực lẫn nhãn rời rạc)."""
    normalized = {}
    for feat in TELCO_FEATURES:
        raw_val = payload.get(feat, "")
        if feat == "SeniorCitizen":
            normalized[feat] = _normalize_senior(raw_val)
        elif feat == "tenure":
            normalized[feat] = _bin_tenure(raw_val)
        elif feat == "MonthlyCharges":
            normalized[feat] = _bin_charge(raw_val, ref_bins["MonthlyCharges"], default_val=64.76)
        elif feat == "TotalCharges":
            normalized[feat] = _bin_charge(raw_val, ref_bins["TotalCharges"], default_val=0.0)
        else:
            normalized[feat] = str(raw_val).strip()
    return normalized


def normalize_telco_dataframe(df: pd.DataFrame, ref_bins: dict):
    """
    Tiền xử lý DataFrame Telco tải lên (chấp nhận file thô, file thiếu cột Churn,
    hoặc file đã rời rạc hóa). Trả về (clean_df_for_model, customer_ids, true_labels).
    """
    missing_cols = [c for c in TELCO_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột đặc trưng bắt buộc của dữ liệu Telco: {', '.join(missing_cols)}")

    customer_ids = df["customerID"].astype(str).tolist() if "customerID" in df.columns else None
    true_labels = df["Churn"].astype(str).str.strip().tolist() if "Churn" in df.columns else None

    work = df[TELCO_FEATURES].copy()
    work["SeniorCitizen"] = work["SeniorCitizen"].apply(_normalize_senior)
    work["tenure"] = work["tenure"].apply(_bin_tenure)
    work["MonthlyCharges"] = work["MonthlyCharges"].apply(
        lambda v: _bin_charge(v, ref_bins["MonthlyCharges"], default_val=64.76)
    )
    work["TotalCharges"] = work["TotalCharges"].apply(
        lambda v: _bin_charge(v, ref_bins["TotalCharges"], default_val=0.0)
    )

    for col in TELCO_FEATURES:
        work[col] = work[col].astype(str).str.strip()

    return work, customer_ids, true_labels


def prepare_custom_dataframe(df: pd.DataFrame, target_col: str, drop_cols: list):
    """
    Tiền xử lý bất kỳ file CSV phân loại nào để chạy được thuật toán ID3 thuần:
    - Bỏ các cột ID thừa (drop_cols)
    - Điền giá trị thiếu (median cho cột số, mode cho cột phân loại)
    - Rời rạc hóa tự động các cột số (> 5 giá trị phân biệt) thành Low / Medium / High
    - Ép tất cả sang str cho thuật toán ID3 thuần.
    """
    if target_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn mục tiêu '{target_col}' trong file CSV.")

    work = df.copy()
    cols_to_drop = [c for c in drop_cols if c in work.columns and c != target_col]
    if cols_to_drop:
        work = work.drop(columns=cols_to_drop)

    work = work.dropna(subset=[target_col])
    if len(work) < 10:
        raise ValueError("Tập dữ liệu có ít hơn 10 dòng hợp lệ, không đủ để chia huấn luyện và kiểm thử.")

    binned_cols = []
    for col in work.columns:
        if col == target_col:
            work[col] = work[col].astype(str).str.strip()
            continue

        # Thử chuyển sang số nếu cột có vẻ là số (kể cả chứa khoảng trắng)
        if pd.api.types.is_numeric_dtype(work[col]):
            series_num = work[col]
        else:
            parsed = pd.to_numeric(work[col].astype(str).str.strip(), errors="coerce")
            valid_ratio = parsed.notna().mean()
            series_num = parsed if valid_ratio >= 0.9 else None

        if series_num is not None:
            med = float(series_num.median()) if series_num.notna().any() else 0.0
            series_num = series_num.fillna(med)
            if series_num.nunique() > 5:
                try:
                    work[col] = pd.qcut(series_num, q=3, labels=["Low", "Medium", "High"], duplicates="drop").astype(str)
                except ValueError:
                    work[col] = pd.cut(series_num, bins=3, labels=["Low", "Medium", "High"]).astype(str)
                binned_cols.append(col)
            else:
                work[col] = series_num.astype(str).str.strip()
        else:
            mode_val = work[col].dropna().mode()
            fill_val = str(mode_val.iloc[0]) if len(mode_val) > 0 else "Unknown"
            work[col] = work[col].fillna(fill_val).replace("", fill_val).astype(str).str.strip()

    feature_cols = [c for c in work.columns if c != target_col]
    if len(feature_cols) == 0:
        raise ValueError("Không còn thuộc tính đầu vào nào sau khi loại bỏ các cột đã chọn.")

    return work, feature_cols, binned_cols


def build_recommendations(normalized_sample: dict, path: list, prediction: str) -> list:
    """Sinh gợi ý hành động chăm sóc khách hàng bám sát các nhánh cây đã đi qua."""
    if prediction != "Yes":
        return [
            "Khách hàng đang ở trạng thái ổn định. Duy trì chất lượng dịch vụ và gửi ưu đãi tri ân định kỳ.",
            "Có thể giới thiệu nâng cấp gói dài hạn hoặc dịch vụ giải trí bổ sung để tăng mức độ gắn kết.",
        ]

    recs = []
    contract = normalized_sample.get("Contract")
    tenure = normalized_sample.get("tenure")
    sec = normalized_sample.get("OnlineSecurity")
    tech = normalized_sample.get("TechSupport")
    internet = normalized_sample.get("InternetService")
    payment = normalized_sample.get("PaymentMethod")

    if contract == "Month-to-month":
        recs.append("Đề xuất chuyển đổi từ hợp đồng từng tháng (Month-to-month) sang gói 1 năm hoặc 2 năm kèm ưu đãi giảm cước 15% trong 3 tháng đầu.")
    if sec == "No" or tech == "No":
        recs.append("Tặng gói trải nghiệm miễn phí Bảo mật trực tuyến (OnlineSecurity) & Hỗ trợ kỹ thuật 24/7 (TechSupport) trong 60 ngày.")
    if tenure == "Short_Term":
        recs.append("Đưa vào chương trình chăm sóc thuê bao mới (≤ 12 tháng): gọi điện khảo sát chất lượng kết nối sau hòa mạng.")
    if internet == "Fiber optic":
        recs.append("Kiểm tra chất lượng đường truyền cáp quang Fiber optic khu vực khách hàng và tối ưu băng thông/thiết bị router.")
    if payment == "Electronic check":
        recs.append("Khuyến khích chuyển sang thanh toán tự động qua thẻ/tài khoản ngân hàng kèm ưu đãi hoàn tiền 5% hóa đơn.")

    if not recs:
        recs.append("Liên hệ tư vấn trực tiếp và áp dụng gói giữ chân khách hàng ưu tiên từ bộ phận CSKH.")
    return recs
