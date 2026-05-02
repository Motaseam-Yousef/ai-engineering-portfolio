import joblib
import pandas as pd

MODEL_PATH = "./models/churn_xgb_pipeline.pkl"

# cache model in memory
_model = None

def load_model(path: str = MODEL_PATH):
    global _model
    if _model is None:
        _model = joblib.load(path)
    return _model


def predict_churn(data):
    """
    data: dict or pandas.DataFrame (must contain same feature columns as training, no 'Churn')
    returns: dict with prediction and probability
    """
    model = load_model()

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0, 1]

    return {
        "prediction": int(pred),
        "churn_probability": float(proba)
    }
sample = {
    "Tenure": 5,
    "PreferredLoginDevice": "Mobile Phone",
    "CityTier": 1,
    "WarehouseToHome": 10,
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Male",
    "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 4,
    "PreferedOrderCat": "Laptop & Accessory",
    "SatisfactionScore": 3,
    "MaritalStatus": "Single",
    "NumberOfAddress": 2,
    "Complain": 1,
    "OrderAmountHikeFromlastYear": 15,
    "CouponUsed": 1,
    "OrderCount": 2,
    "DaySinceLastOrder": 7,
    "CashbackAmount": 150
}

result = predict_churn(sample)
print(result)