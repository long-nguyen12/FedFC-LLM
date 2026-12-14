import argparse
import concurrent.futures
import ipaddress
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dedup import drop_test_duplicates  # noqa: E402
from src.data.evidence_filter import (  # noqa: E402
    clean_query, cutoff_date, filter_results, load_blocklist, stage1_candidates,
)
from src.data.video_claims import load_true, load_veritas  # noqa: E402

SERPER_URL = "https://google.serper.dev/search"
SAVE_EVERY = 50
MAX_RETRIES = 3
THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.IGNORECASE | re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
RERANK_SYSTEM = (
    "You are an impartial retrieval evaluator for video fact-checking. "
    "Do NOT decide whether the claim is true or false, and do NOT prefer pages that support or refute the claim. "
    "Evaluate each web search candidate strictly on: "
    "(1) event_relevance (0-3): 0 = off-topic, different event, or wrong date/place; "
    "1 = same broad topic or person only, without facts about the specific event in the claim; "
    "2 = directly discusses the specific event/action in the claim with some relevant facts; "
    "3 = directly reports key verifiable details (who, what, where, when, quotes, or official data) about the exact event. "
    "(2) source_credibility (0-3): 0 = social post, rumor repost, satire, spam, or clickbait; "
    "1 = unverified blog, forum, tabloid, or press release; "
    "2 = standard regional/national news or reputable organization; "
    "3 = major vetted newsroom, wire service, government/official institution, or peer-reviewed scientific source. "
    "(3) is_factcheck (boolean): true if the page is a fact-check article or explicitly rates/debunks the claim as true/false/fake/hoax. "
    'Return ONLY a JSON object with key "items": '
    '{"items": [{"id": 1, "event_relevance": 0, "source_credibility": 0, "is_factcheck": false}]}.'
)


def read_env_file(env_path=Path(".env")):
    values = {}
    if not env_path.exists():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition("=")
        if sep and key.strip() and value.strip():
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _split_keys(raw_value):
    return [part.strip().strip('"').strip("'") for part in re.split(r"[,\s;]+", raw_value or "") if part.strip()]


def load_serper_keys(env_path=Path(".env")):
    keys = []
    for name in ("SERPER_API_KEYS", "SERPER_API_KEY"):
        keys.extend(_split_keys(os.environ.get(name, "")))
    numbered_env = sorted(
        (int(key.rsplit("_", 1)[1]), value)
        for key, value in os.environ.items()
        if re.fullmatch(r"SERPER_API_KEY_\d+", key)
    )
    for _, value in numbered_env:
        keys.extend(_split_keys(value))
    if env_path.exists():
        numbered_file = []
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, sep, value = stripped.partition("=")
            if not sep:
                continue
            name, val = key.strip(), value.strip()
            if not val:
                continue
            if name in ("SERPER_API_KEYS", "SERPER_API_KEY"):
                keys.extend(_split_keys(val))
            elif re.fullmatch(r"SERPER_API_KEY_\d+", name):
                numbered_file.append((int(name.rsplit("_", 1)[1]), val))
        for _, val in sorted(numbered_file):
            keys.extend(_split_keys(val))
    seen, unique = set(), []
    for key in keys:
        if key and key not in seen:
            seen.add(key)
            unique.append(key)
    return unique


class SerperKeyPool:
    def __init__(self, keys):
        self._keys = list(keys)
        self._exhausted = set()
        self._cursor = 0
        self._lock = threading.Lock()

    def __len__(self):
        return len(self._keys)

    def acquire(self):
        with self._lock:
            for offset in range(len(self._keys)):
                idx = (self._cursor + offset) % len(self._keys)
                if idx not in self._exhausted:
                    self._cursor = idx
                    return idx, self._keys[idx]
        raise SystemExit(f"All {len(self._keys)} Serper API key(s) exhausted; progress has been checkpointed.")

    def rotate(self, idx):
        with self._lock:
            if len(self._keys) - len(self._exhausted) > 1 and self._cursor == idx:
                self._cursor = (idx + 1) % len(self._keys)

    def mark_exhausted(self, idx, reason):
        with self._lock:
            if idx not in self._exhausted:
                self._exhausted.add(idx)
                remaining = len(self._keys) - len(self._exhausted)
                tqdm.write(f"Serper key #{idx + 1}/{len(self._keys)} unavailable ({reason}); {remaining} key(s) left")
                if remaining > 0:
                    for offset in range(1, len(self._keys) + 1):
                        nxt = (idx + offset) % len(self._keys)
                        if nxt not in self._exhausted:
                            self._cursor = nxt
                            break


def env_value(name, env_file):
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()
    return env_file.get(name)


def serper_search(query, key_pool, num=10, cutoff=None):
    full_query = f"{query} before:{cutoff}" if cutoff else query
    body = json.dumps({"q": full_query, "num": num}).encode("utf-8")
    transient = 0
    while True:
        idx, api_key = key_pool.acquire()
        headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
        request = urllib.request.Request(SERPER_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            if error.code in (401, 402, 403) or (error.code == 400 and "credit" in detail.lower()):
                key_pool.mark_exhausted(idx, f"HTTP {error.code}")
                continue
            if error.code == 400:
                raise SystemExit(f"Serper HTTP {error.code}: {detail}")
            transient += 1
            if error.code == 429:
                key_pool.rotate(idx)
            if transient >= MAX_RETRIES:
                raise SystemExit(f"Serper HTTP {error.code}: {detail}")
            time.sleep(2 ** (transient - 1))
        except (urllib.error.URLError, TimeoutError):
            transient += 1
            if transient >= MAX_RETRIES:
                raise
            time.sleep(2 ** (transient - 1))


def chat_endpoint(base_url):
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def models_endpoint(base_url):
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return f"{url.removesuffix('/chat/completions')}/models"
    if url.endswith("/v1"):
        return f"{url}/models"
    return f"{url}/v1/models"


def _is_private_host(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        addr = ipaddress.ip_address(host)
        return addr.is_private or addr.is_loopback or addr.is_link_local
    except ValueError:
        return False


def _open_url(request, timeout):
    if _is_private_host(request.full_url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def resolve_rerank_model(base_url, model_name, api_key=None):
    if model_name:
        return model_name
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(models_endpoint(base_url), headers=headers, method="GET")
    try:
        with _open_url(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8")).get("data") or []
            if data and isinstance(data[0], dict) and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return "default"


def _extract_json(text):
    cleaned = THINK_RE.sub("", text or "").strip()
    fence = FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = cleaned.find(start_char)
        end = cleaned.rfind(end_char)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                continue
    return None


def parse_rerank(text, candidates):
    parsed = _extract_json(text)
    if isinstance(parsed, dict):
        items = parsed.get("items") or parsed.get("results") or parsed.get("candidates") or []
    elif isinstance(parsed, list):
        items = parsed
    else:
        return None
    scores = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        try:
            index = int(entry.get("id"))
        except (TypeError, ValueError):
            continue
        if not 1 <= index <= len(candidates):
            continue
        try:
            rel = max(0, min(3, int(round(float(entry.get("event_relevance", 0))))))
        except (TypeError, ValueError):
            rel = 0
        try:
            cred = max(0, min(3, int(round(float(entry.get("source_credibility", 0))))))
        except (TypeError, ValueError):
            cred = 0
        raw_fc = entry.get("is_factcheck", False)
        is_fc = raw_fc if isinstance(raw_fc, bool) else str(raw_fc).strip().lower() in ("true", "1", "yes")
        scores[candidates[index - 1]["canonical_url"]] = {
            "event_relevance": rel,
            "source_credibility": cred,
            "is_factcheck": is_fc,
        }
    return scores if scores else None


def _llm_post(endpoint, payload, api_key, timeout):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with _open_url(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def rerank_one(record, candidates, base_url, model, api_key, timeout):
    lines = [f"Claim: {record.claim}", "", "Candidates:"]
    for index, cand in enumerate(candidates, 1):
        date_text = cand["date"] or "unknown"
        lines.append(
            f"[{index}] domain={cand['domain']} | tier={cand['source_tier']} | date={date_text}\n"
            f"Title: {cand['title']}\nSnippet: {cand['snippet']}"
        )
    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": "\n".join(lines)},
    ]
    endpoint = chat_endpoint(base_url)
    base_payload = {"model": model, "temperature": 0.0, "max_tokens": 1024, "messages": messages}
    strict_payload = {
        **base_payload,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
    }
    use_strict = True
    for attempt in range(MAX_RETRIES):
        try:
            content = _llm_post(endpoint, strict_payload if use_strict else base_payload, api_key, timeout)
            scores = parse_rerank(content, candidates)
            if scores is not None:
                return record.record_id, scores
            if attempt + 1 == MAX_RETRIES:
                return record.record_id, {}
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace").strip()
            if error.code in (400, 422) and use_strict:
                use_strict = False
                continue
            if error.code in (401, 403) or attempt + 1 == MAX_RETRIES:
                raise SystemExit(f"Rerank HTTP {error.code}: {detail}")
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt + 1 == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)
    return record.record_id, {}


def veritas_cutoffs(veritas_root):
    claims = json.loads((Path(veritas_root) / "claims.json").read_text(encoding="utf-8"))
    return {f"veritas:{entry['claim_id']}": cutoff_date(entry) for entry in claims}


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def fetch_one(record, cutoffs, key_pool, num):
    query = clean_query(record.claim)
    cutoff = cutoffs.get(record.record_id) if cutoffs else None
    response = serper_search(query, key_pool, num=num, cutoff=cutoff) if query else {}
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


def run_client(name, records, cutoffs, raw_path, rerank_path, out_path, blocked_domains, exact_urls, key_pool,
               num, max_items, refilter_only, workers, rerank_url, rerank_model, rerank_api_key,
               rerank_workers, rerank_timeout, min_relevance, min_credibility, drop_low_tier, no_rerank):
    raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}
    if not refilter_only:
        todo = [record for record in records if record.record_id not in raw]
        if todo:
            if not key_pool or not len(key_pool):
                raise SystemExit("SERPER_API_KEY not found in environment or .env")
            dirty = False
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
            try:
                futures = [pool.submit(fetch_one, record, cutoffs, key_pool, num) for record in todo]
                for index, future in enumerate(
                    tqdm(concurrent.futures.as_completed(futures), total=len(todo), desc=f"search | {name}"), 1
                ):
                    record_id, entry = future.result()
                    raw[record_id] = entry
                    dirty = True
                    if index % SAVE_EVERY == 0 or index == len(todo):
                        save_json(raw_path, raw)
                        dirty = False
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)
            finally:
                if dirty:
                    save_json(raw_path, raw)
        elif not raw_path.exists():
            save_json(raw_path, raw)
    rerank = json.loads(rerank_path.read_text(encoding="utf-8")) if rerank_path.exists() else {}
    if rerank_url and not no_rerank and not refilter_only:
        to_score = []
        for record in records:
            if record.record_id in rerank or record.record_id not in raw:
                continue
            candidates, _ = stage1_candidates(raw[record.record_id].get("organic"), blocked_domains, exact_urls)
            if not candidates:
                rerank[record.record_id] = {}
            else:
                to_score.append((record, candidates))
        if to_score:
            with concurrent.futures.ThreadPoolExecutor(max_workers=rerank_workers) as pool:
                futures = [
                    pool.submit(rerank_one, record, cands, rerank_url, rerank_model, rerank_api_key, rerank_timeout)
                    for record, cands in to_score
                ]
                for index, future in enumerate(
                    tqdm(concurrent.futures.as_completed(futures), total=len(to_score), desc=f"rerank | {name}"), 1
                ):
                    record_id, scores = future.result()
                    rerank[record_id] = scores
                    if index % SAVE_EVERY == 0 or index == len(to_score):
                        save_json(rerank_path, rerank)
        elif rerank and not rerank_path.exists():
            save_json(rerank_path, rerank)
    filtered = {}
    blocked_totals = defaultdict(int)
    tier_totals = defaultdict(int)
    rerank_used = 0
    for record_id, entry in tqdm(raw.items(), desc=f"filter | {name}"):
        scores = None if no_rerank else (rerank.get(record_id) or None)
        if scores is not None:
            rerank_used += 1
        results, reasons = filter_results(
            entry.get("organic"), blocked_domains, exact_urls, max_items=max_items,
            rerank_scores=scores, min_relevance=min_relevance, min_credibility=min_credibility,
            drop_low_tier=drop_low_tier,
        )
        for reason, count in reasons.items():
            blocked_totals[reason] += count
        for item in results:
            tier_totals[item.get("source_tier", "standard")] += 1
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
        "rerank_records_used": rerank_used,
        "kept_tiers": dict(tier_totals),
        "blocked": dict(blocked_totals),
    }


def main():
    parser = argparse.ArgumentParser(description="WS1: retrieve, filter, and optionally LLM-rerank offline web evidence")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--clients", nargs="+", choices=("true", "veritas"), default=["true", "veritas"])
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["dev", "test"])
    parser.add_argument("--out-dir", type=Path, default=Path("cache"))
    parser.add_argument("--num", type=int, default=10)
    parser.add_argument("--max-items", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rerank-url", default=None)
    parser.add_argument("--rerank-model", default=None)
    parser.add_argument("--rerank-workers", type=int, default=4)
    parser.add_argument("--rerank-timeout", type=int, default=120)
    parser.add_argument("--min-relevance", type=int, default=2)
    parser.add_argument("--min-credibility", type=int, default=2)
    parser.add_argument("--drop-low-tier", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--refilter-only", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    env_file = read_env_file()
    data = yaml.safe_load(args.config.read_text(encoding="utf-8"))["data"]
    blocked_domains, exact_urls = load_blocklist(data["true_root"], data["veritas_root"])
    key_pool = SerperKeyPool([] if args.refilter_only else load_serper_keys())
    rerank_url = None if args.no_rerank else (args.rerank_url or env_value("RERANK_API_URL", env_file))
    rerank_api_key = env_value("RERANK_API_KEY", env_file)
    rerank_model = (
        resolve_rerank_model(rerank_url, args.rerank_model or env_value("RERANK_MODEL", env_file), rerank_api_key)
        if rerank_url and not args.refilter_only
        else None
    )
    splits = {}
    if "true" in args.clients:
        splits["true"] = load_true(data["true_root"])
    if "veritas" in args.clients:
        splits["veritas"] = load_veritas(data["veritas_root"], defaultdict(str))
    if data.get("drop_test_duplicates", False):
        splits = {name: drop_test_duplicates(value) for name, value in splits.items()}
    cutoffs = {"true": None, "veritas": veritas_cutoffs(data["veritas_root"]) if "veritas" in args.clients else None}
    summary = {"serper_keys_loaded": len(key_pool), "rerank_url": rerank_url, "rerank_model": rerank_model}
    for name in args.clients:
        records = [record for split in args.splits for record in splits[name][split]]
        summary[name] = run_client(
            name, records, cutoffs[name],
            args.out_dir / f"evidence_{name}_raw.json",
            args.out_dir / f"evidence_{name}_rerank.json",
            args.out_dir / f"evidence_{name}.json",
            blocked_domains, exact_urls, key_pool, args.num, args.max_items, args.refilter_only, args.workers,
            rerank_url, rerank_model, rerank_api_key, args.rerank_workers, args.rerank_timeout,
            args.min_relevance, args.min_credibility, args.drop_low_tier, args.no_rerank,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
