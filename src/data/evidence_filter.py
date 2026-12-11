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

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def host_of(url):
    return urlparse(url or "").netloc.lower().removeprefix("www.")


def canonical_url(url):
    parsed = urlparse((url or "").strip())
    host = parsed.netloc.lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((parsed.scheme.lower() or "https", host, path, "", "", ""))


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
    if FACTCHECK_URL_RE.search(url):
        return "factcheck_url"
    title = item.get("title") or ""
    snippet = item.get("snippet") or ""
    if FACTCHECK_TEXT_RE.search(f"{title} {snippet}"):
        return "factcheck_text"
    return None


def filter_results(items, blocked_domains, exact_urls, max_items=3):
    kept, seen = [], set()
    reasons = {}
    for item in items or []:
        reason = block_reason(item, blocked_domains, exact_urls)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            continue
        url = item.get("link") or item.get("url") or ""
        norm = canonical_url(url)
        if norm in seen:
            continue
        seen.add(norm)
        kept.append({
            "url": url,
            "domain": host_of(url),
            "date": (item.get("date") or "").strip(),
            "title": " ".join((item.get("title") or "").split()),
            "snippet": " ".join((item.get("snippet") or "").split()),
        })
        if len(kept) >= max_items:
            break
    return kept, reasons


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
