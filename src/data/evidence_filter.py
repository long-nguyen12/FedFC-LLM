import json
import re
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlparse, urlunparse

GENERAL_NEWS_HOSTS = {
    "aap.com.au", "afp.com", "animalpolitico.com", "apa.at", "apnews.com", "bbc.co.uk", "bbc.com",
    "bol.uol.com.br", "br.de", "dw.com", "efectococuyo.com", "estadao.com.br", "g1.globo.com",
    "globes.co.il", "gwaramedia.com", "health.medicaldialogues.in", "hindi.thequint.com",
    "indiatoday.in", "knack.be", "kompas.com", "ladiaria.com.uy", "lasillavacia.com", "lemonde.fr",
    "liberation.fr", "malayalam.indiatoday.in", "manoramaonline.com", "medicaldialogues.in",
    "noticias.uol.com.br", "observador.pt", "open.online", "pa.media", "rappler.com", "reuters.com",
    "rtve.es", "sbtnews.sbt.com.br", "telemundo.com", "tempo.co", "thedispatch.com", "thejournal.ie",
    "thequint.com", "univision.com", "usatoday.com", "vrt.be", "washingtonpost.com",
    "www1.folha.uol.com.br",
}

HIGH_CREDIBILITY_DOMAINS = GENERAL_NEWS_HOSTS | {
    "abc.net.au", "abcnews.go.com", "aljazeera.com", "arxiv.org", "axios.com", "bloomberg.com",
    "bmj.com", "britannica.com", "cbc.ca", "cbsnews.com", "cdc.gov", "cnn.com", "economist.com",
    "elmundo.es", "elpais.com", "europa.eu", "euronews.com", "forbes.com", "france24.com", "ft.com",
    "hindustantimes.com", "indianexpress.com", "nasa.gov", "nature.com", "nbcnews.com",
    "ncbi.nlm.nih.gov", "ndtv.com", "nejm.org", "nhk.or.jp", "nih.gov", "noaa.gov", "npr.org",
    "nytimes.com", "pbs.org", "politico.com", "pubmed.ncbi.nlm.nih.gov", "science.org",
    "spiegel.de", "tagesschau.de", "theguardian.com", "thehindu.com", "thelancet.com", "time.com",
    "un.org", "who.int", "wikipedia.org", "wsj.com", "zeit.de",
}

LOW_TIER_DOMAINS = {
    "blogspot.com", "breitbart.com", "businesswire.com", "dailymail.co.uk", "einpresswire.com",
    "express.co.uk", "fandom.com", "globenewswire.com", "medium.com", "mirror.co.uk", "nypost.com",
    "prnewswire.com", "rt.com", "sputniknews.com", "substack.com", "thesun.co.uk", "weebly.com",
    "wixsite.com", "wordpress.com",
}

SOCIAL_UGC_DOMAINS = {
    "9gag.com", "bitchute.com", "bsky.app", "dailymotion.com", "facebook.com", "fb.com", "fb.watch",
    "gab.com", "gettr.com", "instagram.com", "linkedin.com", "mastodon.social", "odysee.com",
    "ok.ru", "parler.com", "pinterest.com", "quora.com", "reddit.com", "rumble.com", "snapchat.com",
    "t.me", "telegram.me", "threads.net", "tiktok.com", "truthsocial.com", "tumblr.com",
    "twitch.tv", "twitter.com", "vimeo.com", "vk.com", "weibo.com", "x.com", "youtu.be",
    "youtube.com",
}

UNRELIABLE_DOMAINS = {
    "babylonbee.com", "beforeitsnews.com", "clickhole.com", "duffelblog.com", "gatewaypundit.com",
    "infowars.com", "naturalnews.com", "newspunch.com", "thegatewaypundit.com", "theonion.com",
    "thepeoplesvoice.tv", "waterfordwhispersnews.com", "worldnewsdailyreport.com", "yournewswire.com",
}

ECOMMERCE_DOMAINS = {
    "alibaba.com", "aliexpress.com", "amazon.co.uk", "amazon.com", "amazon.de", "amazon.fr",
    "amazon.in", "apps.apple.com", "ebay.com", "etsy.com", "goodreads.com", "imdb.com",
    "lazada.com", "music.apple.com", "play.google.com", "rottentomatoes.com", "shopee.com",
    "spotify.com", "walmart.com",
}

EXTRA_FACTCHECK_DOMAINS = {
    "africacheck.org", "altnews.in", "annielab.org", "aosfatos.org", "boomlive.in",
    "cekfakta.tempo.co", "checkyourfact.com", "chequeado.com", "climatefeedback.org",
    "colombiacheck.com", "correctiv.org", "demagog.org.pl", "digiteye.in", "dogrula.org",
    "dogrulukpayi.com", "dpa-factchecking.com", "ecuadorchequea.com", "ellinikahoaxes.gr",
    "factcheck.bg", "factcheck.org", "factcheck.vlaanderen", "factcheckcenter.jp",
    "factchecker.gr", "factchecklab.org", "factcheckni.org", "factcheckzw.org",
    "factchequeado.com", "factcrescendo.com", "factly.in", "factnameh.com", "factreview.gr",
    "factual.ro", "fakenews.pl", "faktograf.hr", "fastcheck.cl", "firstcheck.in", "fullfact.org",
    "ghanafact.com", "healthfeedback.org", "hoax-slayer.net", "info-veritas.com", "istinomer.rs",
    "leadstories.com", "lessurligneurs.eu", "logically.ai", "logicallyfacts.com", "lupa.uol.com.br",
    "mafindo.or.id", "maldita.es", "misbar.com", "mygopen.com", "mythdetector.ge",
    "nepalfactcheck.org", "newschecker.co", "newschecker.in", "newsmeter.in", "newsmobile.in",
    "newtral.es", "pagellapolitica.it", "pesacheck.org", "politifact.com", "poynter.org",
    "projetocomprova.com.br", "provereno.media", "science.feedback.org", "snopes.com",
    "sochfactcheck.com", "stopfake.org", "teyit.org", "tfc-taiwan.org.tw", "thip.media",
    "tjekdet.dk", "truthorfiction.com", "turnbackhoax.id", "verafiles.org", "verifica.efe.com",
    "verificat.cat", "verify-sy.com", "vishvasnews.com", "vistinomer.mk", "voxukraine.org",
    "youturn.in",
}

FACTCHECK_URL_RE = re.compile(
    r"(/fact[-_]?check|factcheck|/hoax|/debunk|/fake[-_]?news|/faktencheck|/faktatjek|"
    r"/verificaci|/verifica(/|$)|/desmentido|/chequeo|/chequea|/cek[-_]?fakta|/periksa[-_]?fakta|"
    r"/confere(/|$)|/comprova(/|$)|/bufale|/malditobulo|/buloteca|/detector-de-mentiras|"
    r"/kiem[-_]?chung|/dogrulama|/dogruluk-kontrolu|/krypometer|/cocuyo-chequea|/tfcn(/|$)|"
    r"/webqoof|/fejkotnya|/disinformation|/desinformacion)",
    re.IGNORECASE,
)

FACTCHECK_TEXT_RE = re.compile(
    r"(\bfact[- ]?check(s|ed|ing|er)?\b|\brated\s+(false|true|mostly|mixture|miscaptioned|fake|unproven|pants on fire)\b|"
    r"\b(false|misleading|fake|unfounded|baseless|fabricated)\s+(claim|video|rumor|rumour|post|story)\b|"
    r"\bdebunk(ed|ing|s)?\b|\bhoax(\s+alert)?\b|\bfalsely\s+(claim|link|share|attribute|caption|circulat)\w*\b|"
    r"\b(digitally\s+altered|manipulated\s+video|doctored\s+video|old\s+video\s+shared\s+as)\b|"
    r"\b(snopes|politifact|lead\s+stories|full\s+fact|afp\s+fact\s+check|reuters\s+fact\s+check|"
    r"ap\s+fact\s+check|vishvas\s+news|boom\s+live)\b|\bfaktencheck\b|\bcek\s+fakta\b|\bhoaks\b|"
    r"\bdesmentido\b|\bverificaci[oó]n\b|\bkiểm\s+chứng\b|\btin\s+giả\b|\bfake\s+news\b)",
    re.IGNORECASE,
)

LOW_QUALITY_SNIPPET_RE = re.compile(
    r"(\b403\s+forbidden\b|\b404\s+not\s+found\b|\baccess\s+denied\b|\benable\s+javascript\b|"
    r"\bplease\s+enable\s+cookies\b|\blog\s+in\s+or\s+sign\s+up\b|\bsign\s+in\s+to\s+continue\b|"
    r"\bpage\s+not\s+found\b|\bverify\s+you\s+are\s+(a\s+)?human\b)",
    re.IGNORECASE,
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
OFFICIAL_TLD_RE = re.compile(r"\.(gov|edu|int|mil)(\.[a-z]{2})?$|\.ac\.[a-z]{2}$", re.IGNORECASE)
TIER_WEIGHT = {"high": 2.0, "standard": 0.5, "low": -1.5}
TIER_RANK = {"high": 2, "standard": 1, "low": 0}


def host_of(url):
    return urlparse(url or "").netloc.lower().removeprefix("www.")


def canonical_url(url):
    parsed = urlparse((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower() or "https", host, path, "", "", ""))


def _host_matches(host, domain_set):
    if not host:
        return False
    if host in domain_set:
        return True
    parts = host.split(".")
    return any(".".join(parts[index:]) in domain_set for index in range(1, len(parts) - 1))


def source_tier(host):
    if not host:
        return "low"
    if OFFICIAL_TLD_RE.search(host) or _host_matches(host, HIGH_CREDIBILITY_DOMAINS):
        return "high"
    if _host_matches(host, LOW_TIER_DOMAINS):
        return "low"
    return "standard"


def load_blocklist(true_root=None, veritas_root=None):
    domains = set(EXTRA_FACTCHECK_DOMAINS)
    exact_urls = set()
    if true_root is not None:
        root = Path(true_root)
        for split in ("train_val", "test"):
            for path in (root / split).glob("*.json"):
                entry = json.loads(path.read_text(encoding="utf-8"))
                if entry.get("url"):
                    exact_urls.add(canonical_url(entry["url"]))
    if veritas_root is not None:
        claims = json.loads((Path(veritas_root) / "claims.json").read_text(encoding="utf-8"))
        for entry in claims:
            for review in entry.get("reviews") or []:
                url = review.get("url") or ""
                if url:
                    exact_urls.add(canonical_url(url))
                host = host_of(url)
                if host and host not in GENERAL_NEWS_HOSTS:
                    domains.add(host)
    return domains, exact_urls


def domain_blocked(host, blocked_domains):
    if not host:
        return True
    if host in blocked_domains:
        return True
    parts = host.split(".")
    for index in range(1, len(parts) - 1):
        suffix = ".".join(parts[index:])
        if suffix in blocked_domains and suffix not in GENERAL_NEWS_HOSTS:
            return True
    return False


def block_reason(item, blocked_domains, exact_urls):
    url = item.get("link") or item.get("url") or ""
    if not url:
        return "missing_url"
    if canonical_url(url) in exact_urls:
        return "exact_review_url"
    host = host_of(url)
    if domain_blocked(host, blocked_domains):
        return "blocked_domain"
    if _host_matches(host, SOCIAL_UGC_DOMAINS):
        return "social_ugc"
    if _host_matches(host, UNRELIABLE_DOMAINS):
        return "unreliable_source"
    if _host_matches(host, ECOMMERCE_DOMAINS):
        return "ecommerce_or_media"
    if FACTCHECK_URL_RE.search(url):
        return "factcheck_url"
    title = " ".join((item.get("title") or "").split())
    snippet = " ".join((item.get("snippet") or "").split())
    text = f"{title} {snippet}".strip()
    if FACTCHECK_TEXT_RE.search(text):
        return "factcheck_text"
    if len(text) < 40 or (len(snippet) < 25 and len(title) < 40) or LOW_QUALITY_SNIPPET_RE.search(text):
        return "low_quality_snippet"
    return None


def stage1_candidates(items, blocked_domains, exact_urls, max_per_domain=1):
    candidates, seen_urls = [], set()
    domain_counts, reasons = {}, {}
    for rank, item in enumerate(items or []):
        reason = block_reason(item, blocked_domains, exact_urls)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        url = item.get("link") or item.get("url") or ""
        norm = canonical_url(url)
        if norm in seen_urls:
            reasons["duplicate_url"] = reasons.get("duplicate_url", 0) + 1
            continue
        host = host_of(url)
        if max_per_domain and domain_counts.get(host, 0) >= max_per_domain:
            reasons["duplicate_domain"] = reasons.get("duplicate_domain", 0) + 1
            continue
        seen_urls.add(norm)
        domain_counts[host] = domain_counts.get(host, 0) + 1
        candidates.append({
            "url": url,
            "canonical_url": norm,
            "domain": host,
            "source_tier": source_tier(host),
            "date": (item.get("date") or "").strip(),
            "title": " ".join((item.get("title") or "").split()),
            "snippet": " ".join((item.get("snippet") or "").split()),
            "orig_rank": rank,
        })
    return candidates, reasons


def filter_results(items, blocked_domains, exact_urls, max_items=3, max_per_domain=1,
                   rerank_scores=None, min_relevance=2, min_credibility=2, drop_low_tier=False):
    candidates, reasons = stage1_candidates(items, blocked_domains, exact_urls, max_per_domain=max_per_domain)
    scored = []
    for cand in candidates:
        entry = {
            "url": cand["url"],
            "domain": cand["domain"],
            "source_tier": cand["source_tier"],
            "date": cand["date"],
            "title": cand["title"],
            "snippet": cand["snippet"],
        }
        if rerank_scores is not None:
            judge = rerank_scores.get(cand["canonical_url"])
            if judge is not None:
                if judge.get("is_factcheck"):
                    reasons["llm_factcheck"] = reasons.get("llm_factcheck", 0) + 1
                    continue
                rel = int(judge.get("event_relevance", 0))
                cred = int(judge.get("source_credibility", 0))
                if rel < min_relevance:
                    reasons["llm_low_relevance"] = reasons.get("llm_low_relevance", 0) + 1
                    continue
                if cred < min_credibility:
                    reasons["llm_low_credibility"] = reasons.get("llm_low_credibility", 0) + 1
                    continue
                entry["event_relevance"] = rel
                entry["source_credibility"] = cred
                sort_key = (1, float(rel + cred), float(rel), TIER_RANK[cand["source_tier"]], -cand["orig_rank"])
                scored.append((sort_key, entry))
                continue
        if drop_low_tier and cand["source_tier"] == "low":
            reasons["low_tier"] = reasons.get("low_tier", 0) + 1
            continue
        sort_key = (0, TIER_WEIGHT[cand["source_tier"]] - 0.25 * cand["orig_rank"], 0.0,
                    TIER_RANK[cand["source_tier"]], -cand["orig_rank"])
        scored.append((sort_key, entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:max_items]], reasons


def clean_query(claim, max_words=20):
    text = URL_RE.sub(" ", claim or "")
    text = text.replace('"', " ").replace("\n", " ")
    words = text.split()
    return " ".join(words[:max_words]).strip()


def cutoff_date(entry):
    raw = entry.get("review_date") or entry.get("date") or ""
    if len(raw) < 10:
        return None
    return (date.fromisoformat(raw[:10]) - timedelta(days=1)).isoformat()
