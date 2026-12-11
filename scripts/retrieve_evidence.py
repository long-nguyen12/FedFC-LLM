import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dedup import drop_test_duplicates  # noqa: E402
from src.data.evidence_filter import clean_query, cutoff_date, filter_results, load_blocklist  # noqa: E402
from src.data.video_claims import load_true, load_veritas  # noqa: E402

SERPER_URL = "https://google.serper.dev/search"
SAVE_EVERY = 50
MAX_RETRIES = 3


def load_api_key(env_path=Path(".env")):
    if os.environ.get("SERPER_API_KEY"):
        return os.environ["SERPER_API_KEY"].strip()
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == "SERPER_API_KEY" and value.strip():
                return value.strip().strip('"').strip("'")
    raise SystemExit("SERPER_API_KEY not found in environment or .env")


def serper_search(query, api_key, num=10, cutoff=None):
    full_query = f"{query} before:{cutoff}" if cutoff else query
    payload = {"q": full_query, "num": num}
    body = json.dumps(payload).encode("utf-8")
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    for attempt in range(MAX_RETRIES):
        request = urllib.request.Request(SERPER_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            if error.code in (400, 401, 403):
                raise SystemExit(f"Serper HTTP {error.code}: {detail}")
            if attempt + 1 == MAX_RETRIES:
                raise SystemExit(f"Serper HTTP {error.code}: {detail}")
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt + 1 == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)
    return {}


def veritas_cutoffs(veritas_root):
    claims = json.loads((Path(veritas_root) / "claims.json").read_text(encoding="utf-8"))
    return {f"veritas:{entry['claim_id']}": cutoff_date(entry) for entry in claims}


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def fetch_one(record, cutoffs, api_key, num):
    query = clean_query(record.claim)
    cutoff = cutoffs.get(record.record_id) if cutoffs else None
    response = serper_search(query, api_key, num=num, cutoff=cutoff) if query else {}
    organic = [
        {
            "link": item.get("link") or "",
            "title": item.get("title") or "",
            "snippet": item.get("snippet") or "",
            "date": item.get("date") or "",
        }
        for item in response.get("organic") or []
    ]
    return record.record_id, {"query": query, "cutoff": cutoff, "organic": organic}


def run_client(name, records, cutoffs, raw_path, out_path, blocked_domains, exact_urls, api_key,
               num, max_items, refilter_only, workers):
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}
    if not refilter_only:
        todo = [record for record in records if record.record_id not in raw]
        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fetch_one, record, cutoffs, api_key, num) for record in todo]
                for index, future in enumerate(
                    tqdm(concurrent.futures.as_completed(futures), total=len(todo), desc=f"search | {name}"), 1
                ):
                    record_id, entry = future.result()
                    raw[record_id] = entry
                    if index % SAVE_EVERY == 0 or index == len(todo):
                        save_json(raw_path, raw)
        elif not raw_path.exists():
            save_json(raw_path, raw)
    filtered = {}
    blocked_totals = defaultdict(int)
    for record_id, entry in tqdm(raw.items(), desc=f"filter | {name}"):
        results, reasons = filter_results(entry.get("organic"), blocked_domains, exact_urls, max_items=max_items)
        for reason, count in reasons.items():
            blocked_totals[reason] += count
        filtered[record_id] = {
            "query": entry.get("query") or "",
            "cutoff": entry.get("cutoff"),
            "results": results,
        }
    save_json(out_path, filtered)
    target_ids = {record.record_id for record in records}
    selected = [filtered[record_id] for record_id in target_ids if record_id in filtered]
    nonempty = sum(bool(item["results"]) for item in selected)
    return {
        "cached_total": len(filtered),
        "selected_records": len(selected),
        "with_evidence": nonempty,
        "coverage": nonempty / len(selected) if selected else 0.0,
        "blocked": dict(blocked_totals),
    }


def main():
    parser = argparse.ArgumentParser(description="WS1: retrieve and filter offline web evidence via Serper")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clients", nargs="+", choices=("true", "veritas"), default=["true", "veritas"])
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["dev", "test"])
    parser.add_argument("--out-dir", type=Path, default=Path("cache"))
    parser.add_argument("--num", type=int, default=10)
    parser.add_argument("--max-items", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refilter-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    blocked_domains, exact_urls = load_blocklist(data["true_root"], data["veritas_root"])
    api_key = None if args.refilter_only else load_api_key()
    splits = {}
    if "true" in args.clients:
        splits["true"] = load_true(data["true_root"])
    if "veritas" in args.clients:
        splits["veritas"] = load_veritas(data["veritas_root"], defaultdict(str))
    if data.get("drop_test_duplicates", False):
        splits = {name: drop_test_duplicates(value) for name, value in splits.items()}
    cutoffs = {"true": None, "veritas": veritas_cutoffs(data["veritas_root"]) if "veritas" in args.clients else None}
    summary = {}
    for name in args.clients:
        records = [record for split in args.splits for record in splits[name][split]]
        summary[name] = run_client(
            name, records, cutoffs[name],
            args.out_dir / f"evidence_{name}_raw.json",
            args.out_dir / f"evidence_{name}.json",
            blocked_domains, exact_urls, api_key, args.num, args.max_items, args.refilter_only, args.workers,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
