import re
import string
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src import config

def clean_text(text):
    """
    Cleans raw text by removing HTML tags, punctuation, and converting to lowercase.
    """
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove punctuation and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def fit_tokenizer(texts, vocab_size, oov_token):
    """
    Fits a Keras Tokenizer on the provided texts.
    """
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
    tokenizer.fit_on_texts(texts)
    return tokenizer

def preprocess_texts(texts, tokenizer, max_len, padding_type, trunc_type):
    """
    Converts texts to padded sequences using the fitted tokenizer.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    padded_sequences = pad_sequences(sequences, maxlen=max_len, padding=padding_type, truncating=trunc_type)
    return padded_sequences
