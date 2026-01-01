import os
import pickle
import numpy as np
import tensorflow as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.datasets import imdb
from src import config
from src.preprocessing import clean_text, fit_tokenizer, preprocess_texts

def load_data():
    """
    Loads the IMDB dataset. 
    Since keras.datasets.imdb handles tokenization, we will actually grab the raw text 
    if possible or decode it, but for a custom pipeline demonstration, 
    it's better to use raw strings if available. 
    However, purely for demonstration speed with 'publicly available dataset',
    we can use tensorflow_datasets or download a CSV.
    
    Let's use tensorflow_datasets (tfds) generally, but here we will simulate raw text
    by decoding the keras imdb dataset or just using it directly.
    To strictly follow 'accepts raw text input' requirement, we need to train on text.
    
    Let's download the raw ACL IMDB dataset manually or use tf.keras.utils.get_file for a CSV.
    For simplicity and reliability, we'll assume we can use the 'imdb_reviews' from tensorflow_datasets 
    OR just download a CSV. Let's try downloading a CSV from a public URL.
    """
    print("Loading IMDB dataset...")
    # Using a reliable source for a CSV of IMDB reviews
    dataset_url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
    # Actually, let's use the Keras built-in get_file to download a processed CSV if possible,
    # or just use the decoded IMDB from keras for simplicity REVERSED to text? 
    # No, that's messy.
    
    # Let's use `tensorflow_datasets` if available, or just mock it with Keras IMDB and decode back to text?
    # Decoding back to text is not perfect.
    
    # Better approach: Download dataset from Keras get_file (tar.gz) and extract.
    # OR simpler: Use a public CSV URL.
    
    # Let's use the TFDS approach or Keras IMDB and decode it (easiest for code conciseness if we accept slightly processed text).
    # But user wants "text cleaning", so we should start with text.
    
    # Let's download a CSV:
    url = "https://raw.githubusercontent.com/laxmimerit/IMDB-Movie-Reviews-Large-Dataset-50k/master/train.csv"
    # This might be big.
    
    # Alternative: Use tf.keras.datasets.imdb, get indices, map to words, reconstruct text.
    # This allows us to demonstrate "cleaning" on the reconstructed text, even if it's a bit redundant.
    
    word_index = imdb.get_word_index()
    reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])
    
    def decode_review(text):
        return ' '.join([reverse_word_index.get(i - 3, '?') for i in text])

    (train_data, train_labels), (test_data, test_labels) = imdb.load_data(num_words=config.VOCAB_SIZE)
    
    # Reconstruct text for the sake of the exercise (Cleaning & Tokenization pipeline)
    print("Reconstructing text from IMDB dataset for preprocessing demonstration...")
    train_texts = [decode_review(text) for text in train_data]
    test_texts = [decode_review(text) for text in test_data]
    
    return np.array(train_texts), np.array(train_labels), np.array(test_texts), np.array(test_labels)

def build_model(vocab_size, embedding_dim, max_len):
    """
    Builds the Bidirectional LSTM model.
    """
    model = Sequential([
        Embedding(vocab_size, embedding_dim, input_length=max_len),
        Bidirectional(LSTM(64, return_sequences=True)),
        Bidirectional(LSTM(32)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def main():
    # 1. Load Data
    train_texts, train_labels, test_texts, test_labels = load_data()
    print(f"Loaded {len(train_texts)} training samples and {len(test_texts)} test samples.")
    
    # 2. Preprocessing
    print("Preprocessing texts (cleaning)...")
    train_texts_clean = [clean_text(text) for text in train_texts]
    test_texts_clean = [clean_text(text) for text in test_texts]
    
    # 3. Tokenization
    print("Fitting tokenizer...")
    tokenizer = fit_tokenizer(train_texts_clean, config.VOCAB_SIZE, config.OOV_TOKEN)
    
    print("Padding sequences...")
    train_sequences = preprocess_texts(train_texts_clean, tokenizer, config.MAX_LEN, config.PADDING_TYPE, config.TRUNC_TYPE)
    test_sequences = preprocess_texts(test_texts_clean, tokenizer, config.MAX_LEN, config.PADDING_TYPE, config.TRUNC_TYPE)
    
    # 4. Build Model
    print("Building model...")
    model = build_model(config.VOCAB_SIZE, config.EMBEDDING_DIM, config.MAX_LEN)
    model.summary()
    
    # 5. Train
    print("Training model...")
    history = model.fit(
        train_sequences, train_labels,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        validation_data=(test_sequences, test_labels)
    )
    
    # 6. Save Artifacts
    print("Saving model and tokenizer...")
    model.save(config.MODEL_PATH)
    
    with open(config.TOKENIZER_PATH, 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    print("Training complete and artifacts saved.")

if __name__ == '__main__':
    main()
