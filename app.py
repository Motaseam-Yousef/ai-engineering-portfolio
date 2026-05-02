import streamlit as st
import pandas as pd
from utils.churn_predictor import predict_churn

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
)

st.title("Customer Churn Prediction")

st.divider()

# -------------------------
# Sidebar: feature importance
# -------------------------
st.sidebar.title("Most Related Features")
st.sidebar.markdown("""
1. **Tenure**
2. **Complain**
3. **Preferred Order Category**
4. **Preferred Login Device**
5. **Marital Status**
6. **Number of Address**
7. **Satisfaction Score**
8. **Day Since Last Order**
9. **Payment Mode**
10. **City Tier**
""")

st.sidebar.info(
    "Lower tenure, complaints, and recent inactivity usually increase churn risk."
)

# -------------------------
# Input form
# -------------------------
with st.form("churn_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        Tenure = st.number_input("Tenure", min_value=0, max_value=51, value=8)
        CityTier = st.selectbox("City Tier", [1, 2, 3])
        WarehouseToHome = st.number_input("Warehouse To Home", min_value=5, max_value=127, value=14)
        HourSpendOnApp = st.number_input("Hours Spend On App", min_value=0, max_value=5, value=3)
        NumberOfDeviceRegistered = st.number_input("Number Of Devices Registered", min_value=1, max_value=6, value=4)

    with col2:
        SatisfactionScore = st.slider("Satisfaction Score", min_value=1, max_value=5, value=3)
        NumberOfAddress = st.number_input("Number Of Address", min_value=1, max_value=22, value=3)
        Complain = st.selectbox("Complain", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        OrderAmountHikeFromlastYear = st.number_input("Order Amount Hike From Last Year", min_value=11, max_value=26, value=15)
        CouponUsed = st.number_input("Coupon Used", min_value=0, max_value=16, value=1)

    with col3:
        OrderCount = st.number_input("Order Count", min_value=1, max_value=16, value=2)
        DaySinceLastOrder = st.number_input("Day Since Last Order", min_value=0, max_value=46, value=3)
        CashbackAmount = st.number_input("Cashback Amount", min_value=0.0, max_value=324.99, value=160.05)

        PreferredLoginDevice = st.selectbox(
            "Preferred Login Device",
            ["Mobile Phone", "Computer"]
        )

        PreferredPaymentMode = st.selectbox(
            "Preferred Payment Mode",
            ["Debit Card", "Credit Card", "E wallet", "Cash on Delivery", "UPI"]
        )

    st.subheader("Customer Profile")

    col4, col5, col6 = st.columns(3)

    with col4:
        Gender = st.selectbox("Gender", ["Male", "Female"])

    with col5:
        PreferedOrderCat = st.selectbox(
            "Preferred Order Category",
            ["laptop & accessory", "Mobile Phone", "fashion", "Others"]
        )

    with col6:
        MaritalStatus = st.selectbox(
            "Marital Status",
            ["Married", "Single", "Divorced"]
        )

    submitted = st.form_submit_button("Predict Churn")


# -------------------------
# Prediction
# -------------------------
if submitted:

    sample = {
        "Tenure": Tenure,
        "PreferredLoginDevice": PreferredLoginDevice,
        "CityTier": CityTier,
        "WarehouseToHome": WarehouseToHome,
        "PreferredPaymentMode": PreferredPaymentMode,
        "Gender": Gender,
        "HourSpendOnApp": HourSpendOnApp,
        "NumberOfDeviceRegistered": NumberOfDeviceRegistered,
        "PreferedOrderCat": PreferedOrderCat,
        "SatisfactionScore": SatisfactionScore,
        "MaritalStatus": MaritalStatus,
        "NumberOfAddress": NumberOfAddress,
        "Complain": Complain,
        "OrderAmountHikeFromlastYear": OrderAmountHikeFromlastYear,
        "CouponUsed": CouponUsed,
        "OrderCount": OrderCount,
        "DaySinceLastOrder": DaySinceLastOrder,
        "CashbackAmount": CashbackAmount
    }

    result = predict_churn(sample)

    pred = result["prediction"]
    proba = result["churn_probability"]

    st.divider()

    st.subheader("Prediction Result")

    col_a, col_b = st.columns(2)

    with col_a:
        if pred == 1:
            st.error("Customer is likely to churn")
        else:
            st.success("Customer is likely to stay")

    with col_b:
        st.metric("Churn Probability", f"{proba:.2%}")

    st.progress(proba)

    with st.expander("Input Data"):
        st.dataframe(pd.DataFrame([sample]), use_container_width=True)