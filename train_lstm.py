import tensorflow as tf

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import numpy as np
import os
import pickle


LABELED_CORPUS_PATH = os.path.join("data", "processed", "final_stories_labeled.txt")
MODEL_SAVE_DIR = "models"
MODEL_CHECKPOINT_PATH = os.path.join(MODEL_SAVE_DIR, "lstm_weights-{epoch:02d}-{val_loss:.4f}.keras")
FINAL_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "final_lstm_model.keras")
TOKENIZER_PATH = os.path.join(MODEL_SAVE_DIR, "tokenizer.pkl")


SEQ_LENGTH = 100
EMBEDDING_DIM = 128
LSTM_UNITS = 256
DROPOUT_RATE = 0.4
BATCH_SIZE = 64
EPOCHS = 50

def prepare_data(text_path, seq_length):
    """Load the labeled corpus, tokenize it, and create sequences."""
    print(f"Loading corpus from: {text_path}")
    try:
        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"ERROR: Labeled corpus file not found at {text_path}.")
        return None, None, None, None

    print("Tokenizing text...")
    tokenizer = Tokenizer(filters='', lower=True, oov_token='<UNK>')
    tokenizer.fit_on_texts([text])

    try:
        with open(TOKENIZER_PATH, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"Tokenizer saved to: {TOKENIZER_PATH}")
    except Exception as e:
        print(f"Error saving tokenizer: {e}")

    input_sequences = tokenizer.texts_to_sequences([text])[0]
    vocab_size = len(tokenizer.word_index) + 1
    print(f"Vocabulary Size: {vocab_size}")

    print(f"Creating sequences of length {seq_length}...")
    sequences = []
    for i in range(seq_length, len(input_sequences)):
        sequences.append(input_sequences[i - seq_length : i + 1])

    if not sequences:
        print("ERROR: No sequences were generated.")
        return None, None, None, None

    sequences = np.array(sequences)
    X = sequences[:, :-1]
    y = sequences[:, -1]

    print(f"Data prepared: X shape={X.shape}, y shape={y.shape}")
    return X, y, tokenizer, vocab_size

def build_2x_lstm_model(vocab_size, seq_length, embedding_dim, lstm_units, dropout_rate):
    """Build the 2-layer LSTM model."""
    print("Building the LSTM model...")
    model = Sequential(name="StoryGeneratorLSTM")

    model.add(Embedding(input_dim=vocab_size,
                        output_dim=embedding_dim,
                        name="Embedding"))

    model.add(LSTM(lstm_units, return_sequences=True, name="LSTM_1"))
    model.add(Dropout(dropout_rate, name="Dropout_1"))

    model.add(LSTM(lstm_units, name="LSTM_2"))
    model.add(Dropout(dropout_rate, name="Dropout_2"))

    model.add(Dense(vocab_size, activation='softmax', name="Output_Dense"))


    model.compile(loss='sparse_categorical_crossentropy',
                  optimizer='adam',
                  metrics=['accuracy'])

    print("Model built successfully.")
    model.summary()
    return model

def train_model(model, X, y, batch_size, epochs, checkpoint_path):
    """Train the LSTM model using advanced callbacks."""
    print("\n--- Starting Model Training (High Quality Mode) ---")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)


    checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_loss', verbose=1,
                                 save_best_only=True, mode='min', save_weights_only=False)


    early_stopping = EarlyStopping(monitor='val_loss', patience=10,
                                   verbose=1, restore_best_weights=True)



    lr_scheduler = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )



    history = model.fit(X, y,
                        batch_size=batch_size,
                        epochs=epochs,
                        callbacks=[checkpoint, early_stopping, lr_scheduler],
                        validation_split=0.1)

    print("\n--- Model Training Finished ---")
    model.save(FINAL_MODEL_PATH)
    print(f"Final model saved to: {FINAL_MODEL_PATH}")
    return history


if __name__ == '__main__':

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:

            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Detected and configured {len(gpus)} GPU(s).")
        except RuntimeError as e:
            print(e)
    else:
        print("No GPU detected. Training will run on CPU (slow).")

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


    X_train, y_train, tokenizer, vocab_size = prepare_data(LABELED_CORPUS_PATH, SEQ_LENGTH)

    if X_train is not None and y_train is not None:

        lstm_model = build_2x_lstm_model(vocab_size, SEQ_LENGTH, EMBEDDING_DIM, LSTM_UNITS, DROPOUT_RATE)


        train_history = train_model(lstm_model, X_train, y_train, BATCH_SIZE, EPOCHS, MODEL_CHECKPOINT_PATH)
    else:
        print("Data preparation failed. Exiting.")
