# classify_spam.py
import joblib
from pathlib import Path
import argparse
import sys

# Correct model path
MODEL_PATH = Path('models/spam_model.pkl')

def main():
    parser = argparse.ArgumentParser(description='Classify a message as spam or ham')
    parser.add_argument('text', type=str, help='Message text to classify (quote it)')
    args = parser.parse_args()

    # Check if model exists
    if not MODEL_PATH.exists():
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Please run 'python train_spam.py' first to train the model.")
        sys.exit(1)

    # Load model pipeline
    try:
        model_pipeline = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Make prediction
    try:
        label = model_pipeline.predict([args.text])[0]
        prob = model_pipeline.predict_proba([args.text])[0]
        
        if label == 1:
            print(f"🚨 SPAM (confidence: {prob[1]:.2%})")
        else:
            print(f"✅ HAM (confidence: {prob[0]:.2%})")
            
    except Exception as e:
        print(f"Error making prediction: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()