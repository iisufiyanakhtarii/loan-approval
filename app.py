import streamlit as st
import pandas as pd
import joblib

st.title('Loan Approval Predictor')

# Load models
models = {}
for name in ['LogisticRegression', 'RandomForest', 'SVM']:
    try:
        models[name] = joblib.load(f'model_{name}.joblib')
    except Exception:
        models[name] = None

st.sidebar.header('Input features')

# Load a sample row to build inputs
df = pd.read_csv('loan.csv')
sample = df.drop(columns=['Loan Approved']).iloc[0:1]
inputs = {}
for col in sample.columns:
    if sample[col].dtype == 'int64' or sample[col].dtype == 'float64':
        val = st.sidebar.number_input(col, value=int(sample[col].iloc[0]))
        inputs[col] = val
    else:
        opts = sorted(df[col].dropna().unique().tolist())
        val = st.sidebar.selectbox(col, opts, index=0)
        inputs[col] = val

if st.sidebar.button('Predict'):
    input_df = pd.DataFrame([inputs])
    st.write('Input')
    st.write(input_df)
    for name, model in models.items():
        if model is None:
            st.write(f"Model {name} not found. Run training first.")
            continue
        pred = model.predict(input_df)[0]
        # Map numeric prediction to human-readable label
        label = 'Approved' if int(pred) == 1 else 'Not Approved'
        proba = None
        try:
            proba = model.predict_proba(input_df)[0, 1]
        except Exception:
            pass
        proba_text = f" (prob={round(proba,3)})" if proba is not None else ''
        st.write(f"**{name} Prediction:** {label}{proba_text}")
