# app_spam.py
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title="Spam Classifier", page_icon="📧")
st.title("📧 Spam Email/SMS Classifier")
st.write("Type or paste a message. The model will predict if it's spam or ham (not spam).")

# Load model (Pipeline object contains both vectorizer and classifier)
MODEL_PATH = Path('models/spam_model.pkl')

@st.cache_resource
def load_model():
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        return model_pipeline
    except FileNotFoundError:
        st.error(f"Model file not found at {MODEL_PATH}. Please run train_spam.py first!")
        return None

model_pipeline = load_model()

if model_pipeline is not None:
    # Input area
    text = st.text_area("Message text", height=150, placeholder="Enter your message here...")

    # Prediction
    if st.button("🔍 Predict", type="primary"):
        if not text.strip():
            st.warning("⚠️ Please enter some text")
        else:
            # Make prediction
            pred = model_pipeline.predict([text])[0]
            prob = model_pipeline.predict_proba([text])[0]
            
            # Display results
            if pred == 1:
                st.error("🚨 **SPAM DETECTED**")
                st.metric("Spam Probability", f"{prob[1]:.2%}")
            else:
                st.success("✅ **HAM (Not Spam)**")
                st.metric("Ham Probability", f"{prob[0]:.2%}")
            
            # Additional info
            st.write("---")
            st.write("**Prediction Probabilities:**")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Ham (Not Spam)", f"{prob[0]:.2%}")
            with col2:
                st.metric("Spam", f"{prob[1]:.2%}")
else:
    st.error("Cannot load the model. Please check if the model file exists and run the training script first.")