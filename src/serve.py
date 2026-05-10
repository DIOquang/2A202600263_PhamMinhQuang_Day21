from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
# Cloud SDK: google-cloud-storage (GCP) | boto3 (AWS) | azure-storage-blob (Azure)
from google.cloud import storage   # thay bằng SDK của provider đã chọn
import joblib
import os

app = FastAPI()

# Đọc tên bucket từ biến môi trường (được đặt trong systemd service)
GCS_BUCKET = os.environ.get("GCS_BUCKET", "my-mlops-bucket")
GCS_MODEL_KEY = "models/latest/model.pkl"
MODEL_PATH = os.path.expanduser("~/models/model.pkl")


def download_model():
    """Tải file model.pkl từ GCS về máy khi server khởi động."""
    try:
        # 2.6.1: Tạo một storage.Client()
        client = storage.Client()
        
        # 2.6.2: Lấy bucket bằng client.bucket(GCS_BUCKET)
        bucket = client.bucket(GCS_BUCKET)
        
        # 2.6.3: Lấy blob bằng bucket.blob(GCS_MODEL_KEY)
        blob = bucket.blob(GCS_MODEL_KEY)
        
        # Ensure the directory exists
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        
        # 2.6.4: Tải file xuống bằng blob.download_to_filename(MODEL_PATH)
        blob.download_to_filename(MODEL_PATH)
        
        # 2.6.5: In thông báo thành công
        print(f"Successfully downloaded model from gs://{GCS_BUCKET}/{GCS_MODEL_KEY} to {MODEL_PATH}")
    except Exception as e:
        print(f"Warning: Could not download model from GCS: {e}")
        # If it fails, we might want to check if the model already exists locally
        if not os.path.exists(MODEL_PATH):
            print("Error: Model file does not exist locally and could not be downloaded.")


# Gọi hàm này khi module được import (chạy khi server khởi động)
if not os.environ.get("SKIP_DOWNLOAD"):
    download_model()

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print("Warning: Model not loaded. Prediction endpoint will fail.")


class PredictRequest(BaseModel):
    features: list[float]


@app.get("/health")
def health():
    """Endpoint kiểm tra sức khỏe server. GitHub Actions dùng endpoint này để xác nhận deploy thành công."""
    # 2.6.6: Trả về dict {"status": "ok"}
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    """
    Endpoint suy luận.

    Đầu vào: JSON {"features": [f1, f2, ..., f12]}
    Đầu ra:  JSON {"prediction": <0|1|2>, "label": <"thấp"|"trung_bình"|"cao">}
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # 2.6.7: Kiểm tra len(req.features) == 12.
    if len(req.features) != 12:
        raise HTTPException(status_code=400, detail="Expected 12 features (wine quality)")

    # 2.6.8: Gọi model.predict([req.features]) để lấy kết quả dự đoán.
    prediction = int(model.predict([req.features])[0])

    # 2.6.9: Trả về dict chứa "prediction" (int) và "label" (string).
    # Nhãn: 0 -> "thấp", 1 -> "trung_bình", 2 -> "cao"
    labels = {0: "thấp", 1: "trung_bình", 2: "cao"}
    
    return {
        "prediction": prediction,
        "label": labels.get(prediction, "unknown")
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
