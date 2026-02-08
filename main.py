import streamlit as st
import joblib
import numpy as np

# Load models
models = {
    "Logistic Regression ": "model1.joblib",
    "K-Neighbors ": "model2.joblib",
    "Decision Tree ": "model3.joblib",
    "Gaussian Naive Bayes ": "model4.joblib",
    "Support Vector Machine ": "model5.joblib"
}

st.set_page_config(page_title="Model Predictor Hub", layout="centered")

st.title("🚢  TITANIC  Survival Predictor")
st.markdown("Use the sidebar to switch between different ML models.")

# Sidebar for model selection
selected_model_name = st.sidebar.selectbox("Select a Model", list(models.keys()))
model_path = models[selected_model_name]

# UI for Inputs based on file metadata
st.header(f"Input Features for {selected_model_name}")

col1, col2 = st.columns(2)

with col1:
    sex = st.selectbox("Sex", options=["male", "female"])
    age = st.slider("Age", 0, 100, 30)
    sibsp = st.number_input("Siblings/Spouses Aboard (sibsp)", min_value=0, step=1)

with col2:
    adult_male = st.selectbox("Is Adult Male?", options=[True, False])
    embark_town = st.selectbox("Embark Town", options=["Southampton", "Queenstown", "Cherbourg"])

# Preprocess inputs to match model expected feature names
#  Features: sex, age, sibsp, adult_male, embark_town_Queenstown, embark_town_Southampton
input_data = [
    1 if sex == "male" else 0,
    age,
    sibsp,
    1 if adult_male else 0,
    1 if embark_town == "Queenstown" else 0,
    1 if embark_town == "Southampton" else 0
]

if st.button("Predict Outcome"):
    try:
        # Load the selected model
        model = joblib.load(model_path)
        
        # Make prediction
        prediction = model.predict([input_data])
        probability = model.predict_proba([input_data]) if hasattr(model, "predict_proba") else None
        
        # Display Result
        st.divider()
        if prediction[0] == 1:
            st.success("Result: **Survived**")
        else:
            st.error("Result: **Did Not Survive**")
            
        if probability is not None:
            st.info(f"Confidence: {np.max(probability)*100:.2f}%")
            
    except Exception as e:
        st.error(f"Error loading model: {e}")