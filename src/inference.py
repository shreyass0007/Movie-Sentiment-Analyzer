import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from src import config
from src.preprocessing import clean_text, preprocess_texts

class SentimentPredictor:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.load_artifacts()

    def load_artifacts(self):
        """
        Loads the trained model and tokenizer.
        """
        print("Loading model and tokenizer...")
        try:
            self.model = load_model(config.MODEL_PATH)
            with open(config.TOKENIZER_PATH, 'rb') as handle:
                self.tokenizer = pickle.load(handle)
            print("Artifacts loaded successfully.")
        except Exception as e:
            print(f"Error loading artifacts: {e}")
            raise e

    def predict(self, text):
        """
        Predicts sentiment for a given text.
        Returns dictionry with sentiment and confidence.
        """
        # Preprocess
        clean_txt = clean_text(text)
        padded_seq = preprocess_texts([clean_txt], self.tokenizer, config.MAX_LEN, config.PADDING_TYPE, config.TRUNC_TYPE)
        
        # Predict
        score = self.model.predict(padded_seq)[0][0]
        
        # Interpret
        sentiment = "positive" if score > 0.5 else "negative"
        confidence = float(score) if score > 0.5 else float(1 - score)
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "raw_score": float(score)
        }
