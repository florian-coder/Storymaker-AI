import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import os
import pickle
import re
import Levenshtein


MODEL_SAVE_DIR = "models"
FINAL_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "lstm_weights-08-5.2024.keras")
TOKENIZER_PATH = os.path.join(MODEL_SAVE_DIR, "tokenizer.pkl")
NMF_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "nmf_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_SAVE_DIR, "tfidf_vectorizer.pkl")

SEQ_LENGTH = 100
TOP_P_VALUE = 0.7
MAX_STORY_LENGTH = 300
BOOST_FACTOR = 3.0
NMF_TOP_N_WORDS = 20


MANUAL_GENRE_MAP = {
    0: "PIRATE_ADVENTURE_HOOK_JAKE",
    1: "DOC_MCSTUFFINS_CLINIC",
    2: "MICKEY_CLUBHOUSE_GOOFY",
    3: "SOFIA_PRINCESS_MAGIC",
    4: "MINNIE_BOWTIQUE_FASHION",
    5: "HENRY_HUGGLEMONSTER_FAMILY",
    6: "MICKEY_CLUBHOUSE_DONALD",
    7: "SOFIA_FAMILY_EVENTS",
    8: "MICKEY_CLUBHOUSE_ADVENTURE",
    9: "PIRATE_SEA_ADVENTURE_BUCKY",
    10: "MINNIE_DAISY_ADVENTURES",
    11: "DOC_MCSTUFFINS_KNIGHTS_DINOS",
    12: "DOC_MCSTUFFINS_SPECIAL_TOYS",
    13: "MIXED_WINTER_ANIMALS",
    14: "DOC_MCSTUFFINS_DONNY_TOYS"
}

def load_assets():
    """Load all required models (LSTM, Tokenizer, NMF, Vectorizer)."""
    print("Loading LSTM model (Keras)...")
    model = load_model(FINAL_MODEL_PATH)

    print("Loading tokenizer...")
    with open(TOKENIZER_PATH, 'rb') as f:
        tokenizer = pickle.load(f)

    print("Loading NMF model...")
    with open(NMF_MODEL_PATH, 'rb') as f:
        nmf_model = pickle.load(f)

    print("Loading TF-IDF vectorizer...")
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)

    print("Assets loaded successfully.")
    return model, tokenizer, nmf_model, vectorizer

def get_nmf_keywords(nmf_model, vectorizer, genre_map):
    """Extract NMF keywords for each manually confirmed genre."""
    print("Extracting NMF keywords for boosting...")
    feature_names = vectorizer.get_feature_names_out()
    genre_keywords_map = {}

    for topic_id, genre_name in genre_map.items():
        topic_vector = nmf_model.components_[topic_id]
        top_indices = topic_vector.argsort()[:-NMF_TOP_N_WORDS - 1:-1]
        keywords = [feature_names[i] for i in top_indices]
        genre_keywords_map[genre_name] = keywords

    return genre_keywords_map


def find_best_genre_match(user_input, genre_keywords_map, max_distance_keyword=2, max_distance_genre=4):
    """
    Find the best genre based on user input, checking NMF keywords first.
    """
    user_input_lower = user_input.lower().strip()
    best_match = "GENERAL_STORY"
    min_keyword_distance = max_distance_keyword + 1


    for genre_name, keywords in genre_keywords_map.items():
        for keyword in keywords:
            distance = Levenshtein.distance(user_input_lower, keyword.lower())


            if distance == 0:
                return genre_name


            if distance < min_keyword_distance:
                min_keyword_distance = distance
                best_match = genre_name


    if min_keyword_distance <= max_distance_keyword:
        return best_match


    best_genre_match = None
    min_genre_distance = max_distance_genre + 1

    for genre_name in genre_keywords_map.keys():
        distance = Levenshtein.distance(user_input_lower, genre_name.lower())
        if distance < min_genre_distance:
            min_genre_distance = distance
            best_genre_match = genre_name

    if min_genre_distance <= max_distance_genre:
        return best_genre_match


    return "GENERAL_STORY"

def sample_next_token(probabilities, top_p):
    """Select the next token using Top-P (nucleus) sampling."""
    sorted_indices = np.argsort(probabilities)[::-1]
    sorted_probabilities = probabilities[sorted_indices]

    cumulative_probs = np.cumsum(sorted_probabilities)

    cutoff_index_array = np.where(cumulative_probs > top_p)[0]


    if len(cutoff_index_array) > 0:
        cutoff_index = cutoff_index_array[0]
        valid_indices = sorted_indices[:cutoff_index + 1]
    else:

        valid_indices = sorted_indices[:1]


    if len(valid_indices) == 0:
        valid_indices = sorted_indices[:1]

    valid_probs = probabilities[valid_indices]


    valid_probs = valid_probs / np.sum(valid_probs)

    next_index = np.random.choice(valid_indices, p=valid_probs)

    return next_index

def generate_story(model, tokenizer, genre_keywords_map, user_genre_input, max_length=MAX_STORY_LENGTH, seq_length=SEQ_LENGTH, top_p=TOP_P_VALUE):
    """Main story generation function."""


    corrected_genre = find_best_genre_match(user_genre_input, genre_keywords_map)
    print(f"Detected genre (after correction): {corrected_genre}")


    prompt_string = f"<P> {corrected_genre} </P> <S>"
    seed_sequence = tokenizer.texts_to_sequences([prompt_string])[0]

    current_input_sequence = pad_sequences([seed_sequence], maxlen=seq_length, padding='pre')[0].tolist()
    generated_story_ids = current_input_sequence.copy()


    words_to_boost = genre_keywords_map.get(corrected_genre, [])
    boost_indices = [tokenizer.word_index[w] for w in words_to_boost if w in tokenizer.word_index]

    print(f"Generating story ({max_length} words)...")


    for _ in range(max_length):
        current_input_array = np.array([generated_story_ids[-seq_length:]])

        probabilities = model.predict(current_input_array, verbose=0)[0]


        if boost_indices:
             probabilities[boost_indices] = probabilities[boost_indices] * BOOST_FACTOR


        prob_sum = np.sum(probabilities)
        if prob_sum > 0:
            probabilities /= prob_sum
        else:

            break


        next_index = sample_next_token(probabilities, top_p)

        if next_index == tokenizer.word_index.get('</S>', -1):
            break

        generated_story_ids.append(next_index)


    final_text_raw = tokenizer.sequences_to_texts([generated_story_ids])[0]


    final_text = re.sub(r'<P>.*?</P>', '', final_text_raw, flags=re.IGNORECASE)
    final_text = re.sub(r'<S>|</S>|<UNK>', '', final_text, flags=re.IGNORECASE)
    final_text = re.sub(r'\s+([.,!?;:\'"])', r'\1', final_text)
    final_text = re.sub(r'\s+', ' ', final_text).strip()

    return final_text




if __name__ == '__main__':
    try:
        model, tokenizer, nmf_model, vectorizer = load_assets()

        genre_keywords = get_nmf_keywords(nmf_model, vectorizer, MANUAL_GENRE_MAP)

        print("\n--- AI Story Generator is ready! ---")
        print("Available genres (examples): ", ", ".join(list(MANUAL_GENRE_MAP.values())[:5]))

        while True:
            user_input = input("\nEnter a genre/theme (or 'exit' to quit): ")
            if user_input.lower() == 'exit':
                break

            story = generate_story(model, tokenizer, genre_keywords, user_input)

            print("\n--- GENERATED STORY ---")
            print(story)
            print("--------------------------")

    except Exception as e:
        print(f"\nA critical error occurred during initialization: {e}")
        print("Make sure you ran nmf.py and train_lstm.py and that the models are saved in the /models folder.")
