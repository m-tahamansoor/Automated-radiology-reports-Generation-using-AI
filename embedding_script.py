# File: build_report_embeddings.py
import json
import numpy as np
from tqdm import tqdm

# ------------ CONFIG ------------
GLOVE_PATH = "glove.6B.300d.txt"   # Path to your GloVe pretrained embeddings
REPORTS_PATH = "iu_xray/preprocessed_reports.json"  # Your processed Indiana reports
OUTPUT_CSV = "report_embeddings.csv"    # Output file for embeddings (for ML)
OUTPUT_JSON = "report_embeddings.json"  # Output for readability
EMBEDDING_DIM = 300  # use 50, 100, 200, or 300 depending on GloVe file
# ---------------------------------

def load_glove_vectors(glove_path, embedding_dim):
    """Load GloVe embeddings into a dictionary."""
    print(f"[INFO] Loading GloVe embeddings from {glove_path} ...")
    glove_model = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype="float32")
            if len(vector) == embedding_dim:  # filter unexpected dims
                glove_model[word] = vector
    print(f"[INFO] Loaded {len(glove_model)} word vectors.")
    return glove_model

def build_report_embeddings(reports, glove_model, embedding_dim):
    """Convert each report into an embedding by averaging word vectors."""
    embeddings = {}
    for report_id, tokens in tqdm(reports.items(), desc="Embedding reports"):
        vectors = [glove_model[word] for word in tokens if word in glove_model]
        if vectors:
            report_vec = np.mean(vectors, axis=0)  # average word embeddings
        else:
            report_vec = np.zeros(embedding_dim)  # empty report fallback
        embeddings[report_id] = report_vec.tolist()
    return embeddings

def main():
    # Step 1: Load GloVe
    glove_model = load_glove_vectors(GLOVE_PATH, EMBEDDING_DIM)

    # Step 2: Load processed reports
    with open(REPORTS_PATH, "r", encoding="utf-8") as f:
        reports = json.load(f)
    print(f"[INFO] Loaded {len(reports)} reports.")

    # Step 3: Build embeddings
    report_embeddings = build_report_embeddings(reports, glove_model, EMBEDDING_DIM)

    # Step 4: Save embeddings
    np.savetxt(OUTPUT_CSV, np.array(list(report_embeddings.values()), dtype="float32"))
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report_embeddings, f)

    print(f"[INFO] Embeddings saved to {OUTPUT_CSV} and {OUTPUT_JSON}")

if __name__ == "__main__":
    main()
