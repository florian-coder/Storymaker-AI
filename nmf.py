import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
import os
import pickle


INPUT_CORPUS_PATH = os.path.join("data", "clean_pdfs", "final_stories.txt")
FINAL_LABELED_CORPUS_PATH = os.path.join("data", "processed", "final_stories_labeled.txt")
N_COMPONENTS = 15
TOP_WORDS_PER_TOPIC = 10
MODEL_SAVE_DIR = "models"
NMF_MODEL_PATH = os.path.join(MODEL_SAVE_DIR, "nmf_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_SAVE_DIR, "tfidf_vectorizer.pkl")
DATA_PATH = os.path.join("data", "clean_pdfs", "final_stories_labeled.txt")

def display_topics(model, feature_names, no_top_words):
    """Calculates and displays the top words for each topic."""
    topic_word_map = {}
    print("\n--- Identified Topics (Keywords) ---")
    for topic_idx, topic_vector in enumerate(model.components_):
        top_words_indices = topic_vector.argsort()[:-no_top_words - 1:-1]
        top_words = [feature_names[i] for i in top_words_indices]
        topic_name = f"Topic_{topic_idx+1}"
        topic_word_map[topic_name] = top_words
        print(f"{topic_name} (ID {topic_idx}): {', '.join(top_words)}")
    return topic_word_map

def run_nmf_topic_modeling(data_path, n_components):
    """Runs NMF and returns segments, topic IDs, and topic words."""
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            full_text = f.read()
    except FileNotFoundError:
        print(f"ERROR: File not found at {data_path}.")
        return None, None, None, None, None

    story_segments = re.findall(r'<S>\s*(.*?)\s*</S>', full_text, re.DOTALL)
    if not story_segments:
        print("ERROR: No valid content found between <S> and </S> tags.")
        return None, None, None, None, None
    print(f"Loaded {len(story_segments)} story segments for NMF.")

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_df=0.90, min_df=3, stop_words='english',
                                 token_pattern=r'\b[a-zA-Z]{3,}\b', ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(story_segments)
    feature_names = vectorizer.get_feature_names_out()

    print(f"Applying NMF to find {n_components} topics...")
    nmf_model = NMF(n_components=n_components, random_state=42, max_iter=500,
                    solver='mu', beta_loss='kullback-leibler', l1_ratio=0.5)
    nmf_model.fit(tfidf_matrix)

    topic_word_map = display_topics(nmf_model, feature_names, TOP_WORDS_PER_TOPIC)
    topic_weights = nmf_model.transform(tfidf_matrix)
    dominant_topic_indices = topic_weights.argmax(axis=1)

    print("\nNMF completed.")
    return story_segments, dominant_topic_indices, topic_word_map, nmf_model, vectorizer

def label_stories_with_genre(stories, topics_assigned, genre_map, output_path):
    """Adds <P>GENRE</P> tags and saves the final labeled corpus."""
    final_labeled_corpus = []
    print(f"\nLabeling {len(stories)} stories using the genre map...")
    for story_content, topic_id in zip(stories, topics_assigned):
        genre_name = genre_map.get(topic_id, "GENERAL_STORY")
        header = f"<P> {genre_name} </P>"
        final_labeled_story = f"{header} <S> {story_content.strip()} </S>"
        final_labeled_corpus.append(final_labeled_story)

    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(final_labeled_corpus))
        print(f"Final labeled corpus saved to: {output_path}")
    except Exception as e:
        print(f"ERROR saving labeled corpus: {e}")
    return final_labeled_corpus

if __name__ == '__main__':
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


    stories, topics_assigned, topic_words, fitted_nmf_model, fitted_vectorizer = run_nmf_topic_modeling(INPUT_CORPUS_PATH, N_COMPONENTS)

    if stories is not None:


        print("\n--- REQUIRED MANUAL ACTION ---")
        print("Review the Topic Keywords displayed above.")
        print("Edit the 'MANUAL_GENRE_MAP' dictionary below with meaningful genre names.")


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


        print("\nFinal genre mapping (CHECK THIS CAREFULLY):")
        for topic_id, genre_name in MANUAL_GENRE_MAP.items():
            print(f"  ID {topic_id}: {genre_name}")

        input("\nPress Enter to continue labeling using the map above...")


        label_stories_with_genre(stories, topics_assigned, MANUAL_GENRE_MAP, FINAL_LABELED_CORPUS_PATH)


        try:
            with open(NMF_MODEL_PATH, 'wb') as f:
                pickle.dump(fitted_nmf_model, f)
            with open(VECTORIZER_PATH, 'wb') as f:
                pickle.dump(fitted_vectorizer, f)
            print(f"\nNMF model and Vectorizer saved successfully in '{MODEL_SAVE_DIR}'.")
        except Exception as e:
            print(f"ERROR saving models: {e}")