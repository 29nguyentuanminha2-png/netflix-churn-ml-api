from fastapi import FastAPI, HTTPException
from inference.predictor import predict, load_model

app = FastAPI(title="Netflix Churn Prediction API")


@app.on_event("startup")
def startup_event():
    # Load model khi start server
    try:
        load_model()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed to load model: {e}")


@app.get("/")
def root():
    return {"message": "Netflix churn prediction API is running"}


@app.post("/predict")
def predict_churn(payload: dict):
    try:
        result = predict(payload)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))