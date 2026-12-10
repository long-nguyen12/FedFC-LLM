import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dedup import drop_test_duplicates, normalized  # noqa: E402
from src.data.video_claims import load_true, load_veritas  # noqa: E402

FOLDS, SEED = 5, 42


def settings(transcript_structure, group_folds, transcripts_path):
    features = "TF-IDF, character 2-5 grams, sublinear tf, min_df 2"
    if transcript_structure:
        features += " + standardized transcript_is_empty, log1p(word_count)"
    fold_kind = "stratified group folds (normalized claim)" if group_folds else "stratified folds"
    info = {
        "features": features,
        "classifier": "logistic regression, class-balanced",
        "train_probabilities": f"out-of-fold, {FOLDS} {fold_kind}, seed {SEED}",
        "dev_test_probabilities": "model fit on the whole client train split",
    }
    if transcript_structure:
        info["veritas_transcripts"] = str(transcripts_path)
    return info


def structure_features(records):
    return np.array([[float(not record.transcript.strip()), math.log1p(len(record.transcript.split()))]
                     for record in records], dtype=np.float64)


def fit_predict(fit_records, labels, query_records, transcript_structure=False):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    train_x = vectorizer.fit_transform([record.claim for record in fit_records])
    query_x = vectorizer.transform([record.claim for record in query_records])
    if transcript_structure:
        scaler = StandardScaler()
        train_x = hstack([train_x, csr_matrix(scaler.fit_transform(structure_features(fit_records)))])
        query_x = hstack([query_x, csr_matrix(scaler.transform(structure_features(query_records)))])
    classifier = LogisticRegression(class_weight="balanced", max_iter=2000)
    classifier.fit(train_x, labels)
    return classifier.predict_proba(query_x)


def client_probs(splits, transcript_structure=False, group_folds=False, name="client"):
    train = splits["train"]
    labels = np.array([record.label for record in train])
    if group_folds:
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(
            train, labels, [normalized(record.claim) for record in train]
        )
    else:
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(train, labels)
    folded = np.zeros((len(train), 2))
    for fit, held in tqdm(folds, total=FOLDS, desc=f"bias | {name}"):
        folded[held] = fit_predict([train[i] for i in fit], labels[fit], [train[i] for i in held],
                                   transcript_structure)
    probs = {record.record_id: row.tolist() for record, row in zip(train, folded)}
    others = splits["dev"] + splits["test"]
    for record, row in zip(others, fit_predict(train, labels, others, transcript_structure)):
        probs[record.record_id] = row.tolist()
    dev = splits["dev"]
    guesses = [int(probs[record.record_id][1] > probs[record.record_id][0]) for record in dev]
    summary = {
        "train_claims": len(train),
        "train_out_of_fold_macro_f1": float(f1_score(labels, folded.argmax(1), average="macro")),
        "dev_macro_f1": float(f1_score([record.label for record in dev], guesses, average="macro")),
        "dev_bias_conflicting": sum(guess != record.label for guess, record in zip(guesses, dev)),
        "dev_claims": len(dev),
    }
    return probs, summary


def main():
    parser = argparse.ArgumentParser(description="I2: shortcut bias model per client")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("cache/bias_probs.json"))
    parser.add_argument("--transcript-structure", action="store_true")
    parser.add_argument("--group-folds", action="store_true")
    parser.add_argument("--veritas-transcripts", type=Path)
    args = parser.parse_args()
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    transcripts_path = args.veritas_transcripts or Path(data["veritas_transcripts"])
    transcripts = (json.loads(transcripts_path.read_text(encoding="utf-8"))
                   if args.transcript_structure else defaultdict(str))
    clients = {"true": load_true(data["true_root"]),
               "veritas": load_veritas(data["veritas_root"], transcripts)}
    if data.get("drop_test_duplicates", False):
        clients = {name: drop_test_duplicates(splits) for name, splits in clients.items()}
    probs, summary = {}, {}
    for name, splits in clients.items():
        client, summary[name] = client_probs(splits, args.transcript_structure, args.group_folds, name)
        probs.update(client)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"settings": settings(args.transcript_structure, args.group_folds, transcripts_path),
               "summary": summary, "probs": probs}
    args.out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
