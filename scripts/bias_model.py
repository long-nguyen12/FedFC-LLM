import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dedup import drop_test_duplicates  # noqa: E402
from src.data.video_claims import load_true, load_veritas  # noqa: E402

FOLDS, SEED = 5, 42
SETTINGS = {
    "features": "TF-IDF, character 2-5 grams, sublinear tf, min_df 2",
    "classifier": "logistic regression, class-balanced",
    "train_probabilities": f"out-of-fold, {FOLDS} stratified folds, seed {SEED}",
    "dev_test_probabilities": "model fit on the whole client train split",
}


def fit_predict(texts, labels, queries):
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    classifier = LogisticRegression(class_weight="balanced", max_iter=2000)
    classifier.fit(vectorizer.fit_transform(texts), labels)
    return classifier.predict_proba(vectorizer.transform(queries))


def client_probs(splits):
    train = splits["train"]
    texts = [record.claim for record in train]
    labels = np.array([record.label for record in train])
    folded = np.zeros((len(train), 2))
    for fit, held in StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(texts, labels):
        folded[held] = fit_predict([texts[i] for i in fit], labels[fit], [texts[i] for i in held])
    probs = {record.record_id: row.tolist() for record, row in zip(train, folded)}
    others = splits["dev"] + splits["test"]
    for record, row in zip(others, fit_predict(texts, labels, [record.claim for record in others])):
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
    parser = argparse.ArgumentParser(description="I2: claim-only bias model per client")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("cache/bias_probs.json"))
    args = parser.parse_args()
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    clients = {"true": load_true(data["true_root"]),
               "veritas": load_veritas(data["veritas_root"], defaultdict(str))}
    if data.get("drop_test_duplicates", False):
        clients = {name: drop_test_duplicates(splits) for name, splits in clients.items()}
    probs, summary = {}, {}
    for name, splits in clients.items():
        client, summary[name] = client_probs(splits)
        probs.update(client)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": SETTINGS, "summary": summary, "probs": probs}) + "\n",
                        encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
