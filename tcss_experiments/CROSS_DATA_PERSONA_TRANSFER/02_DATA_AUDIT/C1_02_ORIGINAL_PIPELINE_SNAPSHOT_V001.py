import os
import json
import argparse
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

try:
    from src.config import Config
    from src.logging_utils import setup_file_logging
except ImportError:
    from config import Config
    from logging_utils import setup_file_logging


EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
PCA_DIM = int(os.environ.get("PCA_DIM", 100))
SEED = int(os.environ.get("SEED", 42))
K_RANGE = range(5, 31, 5)


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess PersonaChat for persona-content disentanglement.")
    parser.add_argument(
        "--personachat_dir",
        type=str,
        default=None,
        help="Path to PersonaChat folder containing train_self_original.txt and valid_self_original.txt.",
    )
    parser.add_argument(
        "--force_k",
        type=int,
        default=None,
        help="Force KMeans to use this K. Defaults to FORCE_K env var, then 15.",
    )
    return parser.parse_args()


def get_personachat_dir(personachat_dir=None):
    """Resolve PersonaChat directory without user-specific hardcoded paths."""
    candidate_paths = []
    if personachat_dir is not None:
        candidate_paths.append(personachat_dir)

    env_path = os.environ.get("PERSONACHAT_DIR", None)
    if env_path is not None:
        candidate_paths.append(env_path)

    candidate_paths.extend([
        os.path.join(Config.base_dir, "data", "personachat"),
        os.path.join(Config.base_dir, "data", "Persona-Chat", "personachat"),
        os.path.join(Config.base_dir, "Persona-Chat", "personachat"),
        os.path.join(Config.base_dir, "personachat"),
    ])

    for path in candidate_paths:
        if path is None:
            continue
        path = os.path.abspath(os.path.expanduser(path))
        train_file = os.path.join(path, "train_self_original.txt")
        valid_file = os.path.join(path, "valid_self_original.txt")
        if os.path.exists(train_file) and os.path.exists(valid_file):
            return path

    searched_paths = "\n".join(
        f"  - {os.path.abspath(os.path.expanduser(p))}" for p in candidate_paths if p is not None
    )
    raise FileNotFoundError(
        "Could not locate PersonaChat dataset folder.\n\n"
        "Expected files:\n  train_self_original.txt\n  valid_self_original.txt\n\n"
        "Provide the path with:\n"
        "  python persona_full_pipeline.py --personachat_dir /path/to/personachat\n"
        "or set PERSONACHAT_DIR.\n\n"
        f"Searched paths:\n{searched_paths}"
    )


def clean_utterance(text):
    if not isinstance(text, str):
        return ""
    return text.strip().lower()


def load_and_parse_personachat(personachat_dir=None):
    """
    Load PersonaChat and create separate pseudo-speaker blocks for Speaker A and B.
    Persona descriptions are not used for clustering.
    """
    dataset_path = get_personachat_dir(personachat_dir=personachat_dir)
    train_file = os.path.join(dataset_path, "train_self_original.txt")
    valid_file = os.path.join(dataset_path, "valid_self_original.txt")

    speakers = []

    def process_file(file_path, split_name):
        current_persona = []  # stored only while parsing; not used for clustering.
        speaker_a_utterances = []
        speaker_b_utterances = []
        dialogue_id = 0

        def flush_dialogue():
            nonlocal current_persona, speaker_a_utterances, speaker_b_utterances, dialogue_id

            if len(speaker_a_utterances) > 0:
                speakers.append({
                    "speaker_id": f"{split_name}_{dialogue_id}_A",
                    "dialogue_id": f"{split_name}_{dialogue_id}",
                    "source_split": split_name,
                    "speaker_side": "A",
                    "utterances": speaker_a_utterances.copy(),
                })

            if len(speaker_b_utterances) > 0:
                speakers.append({
                    "speaker_id": f"{split_name}_{dialogue_id}_B",
                    "dialogue_id": f"{split_name}_{dialogue_id}",
                    "source_split": split_name,
                    "speaker_side": "B",
                    "utterances": speaker_b_utterances.copy(),
                })

            if len(speaker_a_utterances) > 0 or len(speaker_b_utterances) > 0:
                dialogue_id += 1

            current_persona = []
            speaker_a_utterances = []
            speaker_b_utterances = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(" ", 1)
                if len(parts) != 2:
                    continue

                turn_number, rest = parts

                if (
                    turn_number == "1"
                    and rest.startswith("your persona:")
                    and (len(speaker_a_utterances) > 0 or len(speaker_b_utterances) > 0)
                ):
                    flush_dialogue()

                if rest.startswith("your persona:"):
                    persona_text = rest.replace("your persona:", "").strip()
                    if persona_text:
                        current_persona.append(persona_text)
                    continue

                if rest.startswith("partner's persona:"):
                    continue

                if "\t" in rest:
                    dialog_parts = rest.split("\t")
                    if len(dialog_parts) >= 1:
                        utt_a = clean_utterance(dialog_parts[0])
                        if len(utt_a) > 3:
                            speaker_a_utterances.append(utt_a)
                    if len(dialog_parts) >= 2:
                        utt_b = clean_utterance(dialog_parts[1])
                        if len(utt_b) > 3:
                            speaker_b_utterances.append(utt_b)

        flush_dialogue()

    process_file(train_file, "train")
    process_file(valid_file, "valid")

    total_utterances = sum(len(sp["utterances"]) for sp in speakers)
    speaker_a_count = sum(1 for sp in speakers if sp["speaker_side"] == "A")
    speaker_b_count = sum(1 for sp in speakers if sp["speaker_side"] == "B")

    print("Total pseudo-speaker blocks:", len(speakers))
    print("Speaker A blocks:", speaker_a_count)
    print("Speaker B blocks:", speaker_b_count)
    print("Total utterances:", total_utterances)
    return speakers


def embed_speaker_utterances(speakers):
    """Create one embedding per pseudo-speaker using mean-pooled utterance embeddings."""
    if len(speakers) == 0:
        raise ValueError("No speaker blocks available for embedding.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    speaker_embeddings = []

    for sp in speakers:
        utterances = [
            clean_utterance(utt)
            for utt in sp["utterances"]
            if isinstance(utt, str) and len(utt.strip()) > 3
        ]
        if len(utterances) == 0:
            emb_dim = model.get_sentence_embedding_dimension()
            speaker_embeddings.append(np.zeros(emb_dim, dtype=np.float32))
            continue

        utterance_embeddings = model.encode(utterances, show_progress_bar=False, convert_to_numpy=True)
        speaker_embeddings.append(np.mean(utterance_embeddings, axis=0))

    embeddings = np.vstack(speaker_embeddings)
    print("Speaker utterance embedding shape:", embeddings.shape)
    return embeddings


def split_speakers_before_clustering(speakers, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """Split pseudo-speaker blocks before PCA and KMeans to avoid transductive preprocessing."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    train_speakers, temp_speakers = train_test_split(
        speakers,
        train_size=train_ratio,
        random_state=seed,
        shuffle=True,
    )
    val_size_adjusted = val_ratio / (val_ratio + test_ratio)
    val_speakers, test_speakers = train_test_split(
        temp_speakers,
        train_size=val_size_adjusted,
        random_state=seed,
        shuffle=True,
    )
    print("Train speaker blocks:", len(train_speakers))
    print("Validation speaker blocks:", len(val_speakers))
    print("Test speaker blocks:", len(test_speakers))
    return train_speakers, val_speakers, test_speakers


def fit_pca_on_train(train_embeddings, val_embeddings, test_embeddings, pca_dim=100):
    """Fit PCA only on training embeddings; transform validation/test using the fitted PCA."""
    max_components = min(pca_dim, train_embeddings.shape[0] - 1, train_embeddings.shape[1])
    if max_components < 1:
        raise ValueError("Not enough training samples to fit PCA.")

    pca = PCA(n_components=max_components, random_state=SEED)
    train_reduced = pca.fit_transform(train_embeddings)
    val_reduced = pca.transform(val_embeddings)
    test_reduced = pca.transform(test_embeddings)

    print("PCA dimension used:", max_components)
    print("Train reduced shape:", train_reduced.shape)
    print("Validation reduced shape:", val_reduced.shape)
    print("Test reduced shape:", test_reduced.shape)
    return train_reduced, val_reduced, test_reduced, pca


def find_best_k_train_only(train_embeddings, k_range=K_RANGE, force_k=None):
    """Select K on training embeddings only. Initial/default run uses force_k=15."""
    if force_k is not None:
        print(f"FORCE_K detected. Using K = {force_k}")
        return int(force_k)

    best_k = None
    best_score = -1.0
    for k in k_range:
        if k >= len(train_embeddings):
            continue
        kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = kmeans.fit_predict(train_embeddings)
        score = silhouette_score(train_embeddings, labels)
        print(f"K = {k}, train silhouette score = {score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k

    if best_k is None:
        raise ValueError("Could not select K. Check training data size.")
    print(f"Best K selected from training data only: {best_k}")
    return best_k


def assign_clusters_train_only(
    train_speakers,
    val_speakers,
    test_speakers,
    train_embeddings,
    val_embeddings,
    test_embeddings,
    k,
):
    """Fit KMeans only on training embeddings and predict labels for validation/test."""
    kmeans = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    train_labels = kmeans.fit_predict(train_embeddings)
    val_labels = kmeans.predict(val_embeddings)
    test_labels = kmeans.predict(test_embeddings)

    for sp, label in zip(train_speakers, train_labels):
        sp["cluster_id"] = int(label)
    for sp, label in zip(val_speakers, val_labels):
        sp["cluster_id"] = int(label)
    for sp, label in zip(test_speakers, test_labels):
        sp["cluster_id"] = int(label)

    print("KMeans fitted on training data only.")
    print("Assigned train labels:", len(train_labels))
    print("Assigned validation labels:", len(val_labels))
    print("Assigned test labels:", len(test_labels))
    return train_speakers, val_speakers, test_speakers, kmeans


def flatten_data(speaker_data):
    """Convert pseudo-speaker blocks into utterance-level examples."""
    flattened = []
    for sp in speaker_data:
        label = int(sp["cluster_id"])
        for utterance in sp["utterances"]:
            utterance = clean_utterance(utterance)
            if len(utterance) <= 3:
                continue
            flattened.append({
                "text": utterance,
                "label": label,
                "speaker_id": sp.get("speaker_id"),
                "dialogue_id": sp.get("dialogue_id"),
                "speaker_side": sp.get("speaker_side"),
                "source_split": sp.get("source_split"),
            })
    return flattened


def save_json(data, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_preprocessing_summary(
    output_dir,
    best_k,
    train_speakers,
    val_speakers,
    test_speakers,
    train_data,
    val_data,
    test_data,
    personachat_dir,
):
    os.makedirs(output_dir, exist_ok=True)
    summary = {
        "best_k": int(best_k),
        "embedding_model": EMBEDDING_MODEL,
        "pca_dim": int(PCA_DIM),
        "personachat_dir": personachat_dir,
        "train_speaker_blocks": len(train_speakers),
        "val_speaker_blocks": len(val_speakers),
        "test_speaker_blocks": len(test_speakers),
        "train_utterances": len(train_data),
        "val_utterances": len(val_data),
        "test_utterances": len(test_data),
        "processed_data_dir": Config.processed_data_dir,
        "preprocessing_results_dir": output_dir,
    }
    summary_path = os.path.join(output_dir, "preprocessing_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Saved preprocessing summary:", summary_path)


def main(force_k=None, personachat_dir=None):
    """Full corrected preprocessing pipeline."""
    resolved_personachat_dir = get_personachat_dir(personachat_dir=personachat_dir)

    print("=" * 80)
    print("Preprocessing configuration")
    print("=" * 80)
    print("Project root:", Config.base_dir)
    print("PersonaChat dir:", resolved_personachat_dir)
    print("Embedding model:", EMBEDDING_MODEL)
    print("Default / forced K:", force_k)
    print("Processed data dir:", Config.processed_data_dir)
    print("Preprocessing results root:", Config.preprocessing_results_dir)
    print("=" * 80)

    speakers = load_and_parse_personachat(personachat_dir=resolved_personachat_dir)
    train_speakers, val_speakers, test_speakers = split_speakers_before_clustering(
        speakers=speakers,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=SEED,
    )

    train_embeddings = embed_speaker_utterances(train_speakers)
    val_embeddings = embed_speaker_utterances(val_speakers)
    test_embeddings = embed_speaker_utterances(test_speakers)

    train_reduced, val_reduced, test_reduced, _ = fit_pca_on_train(
        train_embeddings=train_embeddings,
        val_embeddings=val_embeddings,
        test_embeddings=test_embeddings,
        pca_dim=PCA_DIM,
    )

    best_k = find_best_k_train_only(train_embeddings=train_reduced, k_range=K_RANGE, force_k=force_k)

    train_speakers, val_speakers, test_speakers, _ = assign_clusters_train_only(
        train_speakers=train_speakers,
        val_speakers=val_speakers,
        test_speakers=test_speakers,
        train_embeddings=train_reduced,
        val_embeddings=val_reduced,
        test_embeddings=test_reduced,
        k=best_k,
    )

    train_data = flatten_data(train_speakers)
    val_data = flatten_data(val_speakers)
    test_data = flatten_data(test_speakers)

    save_json(train_data, Config.train_path)
    save_json(val_data, Config.val_path)
    save_json(test_data, Config.test_path)

    preprocessing_output_dir = os.path.join(Config.preprocessing_results_dir, f"k{best_k}")
    save_preprocessing_summary(
        output_dir=preprocessing_output_dir,
        best_k=best_k,
        train_speakers=train_speakers,
        val_speakers=val_speakers,
        test_speakers=test_speakers,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        personachat_dir=resolved_personachat_dir,
    )

    print("=" * 80)
    print("Preprocessing completed")
    print("=" * 80)
    print("Saved train data:", Config.train_path, len(train_data))
    print("Saved validation data:", Config.val_path, len(val_data))
    print("Saved test data:", Config.test_path, len(test_data))
    print("Final K:", best_k)
    print("=" * 80)


if __name__ == "__main__":
    args = parse_args()
    if args.force_k is not None:
        force_k_value = int(args.force_k)
        print(f"--force_k provided. Using K = {force_k_value}")
    else:
        force_k_env = os.environ.get("FORCE_K", None)
        if force_k_env is None:
            force_k_value = 15
            print("No FORCE_K provided. Using default K = 15.")
        else:
            force_k_value = int(force_k_env)
            print(f"FORCE_K provided. Using K = {force_k_value}")

    preprocessing_log_dir = os.path.join(Config.preprocessing_results_dir, f"k{force_k_value}")
    preprocessing_log_path = os.path.join(preprocessing_log_dir, f"preprocessing_log_k{force_k_value}.txt")
    setup_file_logging(preprocessing_log_path)

    main(force_k=force_k_value, personachat_dir=args.personachat_dir)
