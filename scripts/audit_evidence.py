import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dedup import drop_test_duplicates, normalized 
from src.data.evidence_filter import FACTCHECK_TEXT_RE 
from src.data.video_claims import load_true, load_veritas 

FOLDS, SEED = 5, 42


def render_items(items):
    parts = []
    for item in items or []:
        prefix = f"[{item['date']}] " if item.get("date") else ""
        parts.append(f"{prefix}{item.get('title', '')} — {item.get('snippet', '')}".strip())
    return "\n".join(parts)


def probe_scores(records, evidence):
    if len(records) < FOLDS * 2:
        return None
    labels = np.array([record.label for record in records])
    if len(set(labels.tolist())) < 2:
        return None
    groups = [normalized(record.claim) for record in records]
    texts = [render_items(evidence[record.record_id]["results"]) for record in records]
    domains = [
        " ".join(
            f"{item.get('domain', '')} tier_{item.get('source_tier', 'standard')}"
            for item in (evidence[record.record_id]["results"] or [])
        )
        for record in records
    ]
    struct = np.array([
        [
            float(not evidence[record.record_id]["results"]),
            float(len(evidence[record.record_id]["results"])),
            math.log1p(len(text.split())),
        ]
        for record, text in zip(records, texts)
    ], dtype=np.float64)
    folds = list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(records, labels, groups))
    text_pred = np.zeros(len(records), dtype=int)
    struct_pred = np.zeros(len(records), dtype=int)
    domain_pred = np.zeros(len(records), dtype=int)
    for fit, held in tqdm(folds, total=FOLDS, desc="audit probe"):
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
        train_x = vec.fit_transform([texts[i] for i in fit])
        held_x = vec.transform([texts[i] for i in held])
        if train_x.shape[1] > 0:
            clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(train_x, labels[fit])
            text_pred[held] = clf.predict(held_x)
        dvec = TfidfVectorizer(token_pattern=r"(?u)\S+", min_df=2)
        train_d = dvec.fit_transform([domains[i] for i in fit])
        held_d = dvec.transform([domains[i] for i in held])
        if train_d.shape[1] > 0:
            dclf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(train_d, labels[fit])
            domain_pred[held] = dclf.predict(held_d)
        scaler = StandardScaler()
        s_fit = scaler.fit_transform(struct[fit])
        s_held = scaler.transform(struct[held])
        s_clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(s_fit, labels[fit])
        struct_pred[held] = s_clf.predict(s_held)
    return {
        "evidence_text_oof_macro_f1": float(f1_score(labels, text_pred, average="macro")),
        "evidence_structure_oof_macro_f1": float(f1_score(labels, struct_pred, average="macro")),
        "source_domain_oof_macro_f1": float(f1_score(labels, domain_pred, average="macro")),
    }


def source_quality(records, evidence):
    tier_counts = Counter()
    domain_counts = Counter()
    rel_scores, cred_scores = [], []
    high_by_label = {}
    for label in (0, 1):
        items = [
            item
            for record in records
            if record.label == label
            for item in (evidence[record.record_id]["results"] or [])
        ]
        high_by_label[str(label)] = (
            sum(item.get("source_tier") == "high" for item in items) / len(items) if items else None
        )
    for record in records:
        for item in evidence[record.record_id]["results"] or []:
            tier_counts[item.get("source_tier", "standard")] += 1
            if item.get("domain"):
                domain_counts[item["domain"]] += 1
            if "event_relevance" in item:
                rel_scores.append(float(item["event_relevance"]))
            if "source_credibility" in item:
                cred_scores.append(float(item["source_credibility"]))
    total_items = sum(tier_counts.values())
    return {
        "total_kept_items": total_items,
        "tier_counts": {tier: tier_counts.get(tier, 0) for tier in ("high", "standard", "low")},
        "tier_shares": {
            tier: tier_counts.get(tier, 0) / total_items if total_items else 0.0
            for tier in ("high", "standard", "low")
        },
        "high_tier_share_by_label": high_by_label,
        "mean_event_relevance": sum(rel_scores) / len(rel_scores) if rel_scores else None,
        "mean_source_credibility": sum(cred_scores) / len(cred_scores) if cred_scores else None,
        "top_domains": domain_counts.most_common(15),
    }


def audit_client(name, splits, evidence, sample_count):
    report = {"splits": {}, "overall": {}}
    covered_records = []
    for split_name, records in splits.items():
        present = [record for record in records if record.record_id in evidence]
        if not present:
            continue
        covered_records.extend(present)
        by_label = {}
        for label in (0, 1):
            subset = [record for record in present if record.label == label]
            hits = sum(bool(evidence[record.record_id]["results"]) for record in subset)
            by_label[str(label)] = {
                "claims": len(subset),
                "with_evidence": hits,
                "coverage": hits / len(subset) if subset else None,
            }
        all_hits = sum(bool(evidence[record.record_id]["results"]) for record in present)
        leaked = sum(
            bool(FACTCHECK_TEXT_RE.search(render_items(evidence[record.record_id]["results"])))
            for record in present
        )
        rates = [entry["coverage"] for entry in by_label.values() if entry["coverage"] is not None]
        report["splits"][split_name] = {
            "claims": len(present),
            "coverage": all_hits / len(present),
            "coverage_by_label": by_label,
            "label_coverage_gap": max(rates) - min(rates) if len(rates) == 2 else None,
            "verdict_keyword_leakage": leaked / len(present),
            "mean_items": sum(len(evidence[record.record_id]["results"]) for record in present) / len(present),
        }
    if covered_records:
        all_hits = sum(bool(evidence[record.record_id]["results"]) for record in covered_records)
        leaked = sum(
            bool(FACTCHECK_TEXT_RE.search(render_items(evidence[record.record_id]["results"])))
            for record in covered_records
        )
        rates = []
        for label in (0, 1):
            subset = [record for record in covered_records if record.label == label]
            if subset:
                rates.append(sum(bool(evidence[record.record_id]["results"]) for record in subset) / len(subset))
        gap = max(rates) - min(rates) if len(rates) == 2 else None
        report["overall"] = {
            "claims": len(covered_records),
            "coverage": all_hits / len(covered_records),
            "label_coverage_gap": gap,
            "verdict_keyword_leakage": leaked / len(covered_records),
            "criteria": {
                "coverage_at_least_0.7": all_hits / len(covered_records) >= 0.7,
                "label_gap_at_most_0.1": gap is not None and gap <= 0.1,
                "leakage_at_most_0.02": leaked / len(covered_records) <= 0.02,
            },
            "probes": probe_scores(covered_records, evidence),
            "source_quality": source_quality(covered_records, evidence),
        }
        rng = random.Random(f"ws2:{SEED}:{name}")
        picks = rng.sample(covered_records, min(sample_count, len(covered_records)))
        report["samples"] = [
            {
                "record_id": record.record_id,
                "label": record.label,
                "claim": record.claim,
                "query": evidence[record.record_id]["query"],
                "cutoff": evidence[record.record_id]["cutoff"],
                "results": evidence[record.record_id]["results"],
            }
            for record in picks
        ]
    return report


def main():
    parser = argparse.ArgumentParser(description="WS2: audit retrieved web evidence for coverage, leakage, shortcuts")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, default=Path("cache"))
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    clients = {
        "true": load_true(data["true_root"]),
        "veritas": load_veritas(data["veritas_root"], defaultdict(str)),
    }
    if data.get("drop_test_duplicates", False):
        clients = {name: drop_test_duplicates(splits) for name, splits in clients.items()}
    report = {}
    for name, splits in clients.items():
        path = args.evidence_dir / f"evidence_{name}.json"
        if not path.exists():
            continue
        evidence = json.loads(path.read_text(encoding="utf-8"))
        report[name] = audit_client(name, splits, evidence, args.samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    compact = {name: {k: v for k, v in entry.items() if k != "samples"} for name, entry in report.items()}
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
