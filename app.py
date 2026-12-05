"""
ShelfSense: a simple local Streamlit dashboard.

Run:  streamlit run app.py
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Reuse the training code so features are built the same way in both places
from train_model import CATEGORY_DEMAND, LABELS, MODEL_PATH, add_features

# Recommendations are fixed rules written by hand, not learned by the model
RECOMMENDATIONS = {
    "LOW": "Keep normal operations. Sell oldest stock first and keep monitoring.",
    "MEDIUM": "Move this stock to the front, consider a small offer and "
              "reduce the next order.",
    "HIGH": "Act now: consider a discount or bundle offer, pause reordering "
            "and check the stock daily.",
}

st.set_page_config(page_title="ShelfSense")
st.title("ShelfSense")
st.caption("Perishable inventory risk prediction. Learning project trained on "
           "SYNTHETIC data. Do not use it for real business decisions.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train_model.py` first.")
    st.stop()

# Only load .joblib files you created yourself: loading one can run code
saved = joblib.load(MODEL_PATH)

# --- Inputs (limits match the ranges in the training data) ---
category = st.selectbox("Product category", list(CATEGORY_DEMAND))
days = st.number_input("Days remaining until expiry", 1, 15, 5)
stock = st.number_input("Current stock quantity (units)", 10, 300, 100)
sales = st.number_input("Average daily sales (units)", 1.0, 30.0, 10.0, step=0.5)

# --- Prediction ---
if st.button("Predict risk", type="primary"):
    new_item = pd.DataFrame([{
        "category": category,
        "days_to_expiry": days,
        "stock_quantity": stock,
        "avg_daily_sales": sales,
    }])
    features = add_features(new_item)
    risk = saved["model"].predict(features)[0]

    show = {"LOW": st.success, "MEDIUM": st.warning, "HIGH": st.error}[risk]
    show(f"{risk} risk")
    st.write("**Recommendation:**", RECOMMENDATIONS[risk])
    st.caption(
        "Simple arithmetic check (not the model): about "
        f"{features['expected_leftover'].iloc[0]:.0f} units would be left at "
        "the average sales rate."
    )

# --- Model evaluation ---
st.divider()
st.subheader("Model evaluation")
st.write(f"Measured on {saved['test_rows']} synthetic test rows.")

for column, (name, value) in zip(st.columns(4), saved["metrics"].items()):
    column.metric(name, f"{value:.1%}")
st.caption(f"Baseline (always guess the most common class): "
           f"{saved['baseline_accuracy']:.1%} accuracy. Hand-written formula without "
           f"ML: {saved['rule_accuracy']:.1%} accuracy.")

st.write("**Confusion matrix**")
figure, axis = plt.subplots(figsize=(5, 4))
sns.heatmap(saved["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
            xticklabels=LABELS, yticklabels=LABELS, ax=axis)
axis.set_xlabel("Predicted")
axis.set_ylabel("Actual")
st.pyplot(figure)
plt.close(figure)

with st.expander("Per-class report"):
    st.code(saved["report"])
