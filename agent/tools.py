"""Retrieval and exact-span integrity checks. No implicit network fallback."""

import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import quote

import httpx
from sklearn.feature_extraction.text import TfidfVectorizer

from agent.state import Source, Span


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_sources(query, sources, k):
    """Stable TF-IDF ranking, excluding zero-overlap documents."""
    if k < 1:
        raise ValueError("retrieval depth must be positive")
    if not sources:
        return []
    sources = [Source.model_validate(s).model_dump() for s in sources]
    ids = [s["source_id"] for s in sources]
    if len(set(ids)) != len(ids):
        raise ValueError("source_id must be unique")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    try:
        matrix = vectorizer.fit_transform([s["title"] + " " + s["text"] for s in sources])
    except ValueError:
        return []
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    order = sorted(range(len(sources)), key=lambda i: (-scores[i], ids[i]))
    return [sources[i] for i in order[:k] if scores[i] > 0]


class LocalRetriever:
    def __init__(self, path):
        self.sources = load_jsonl(path)

    def __call__(self, query, k, source_id=None):
        eligible = [s for s in self.sources if source_id is None or s["source_id"] == source_id]
        if source_id is not None:
            if len(eligible) > 1:
                raise ValueError("source_id must be unique")
            return [Source.model_validate(s).model_dump() for s in eligible]
        return rank_sources(query, eligible, k)


class EuropePMCRetriever:
    """Open-access records only. Uses abstracts, never implies full-text review."""

    endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def __init__(self, cache_dir="data/cache"):
        self.cache_dir = Path(cache_dir)

    def __call__(self, query, k, source_id=None):
        if not 1 <= k <= 100:
            raise ValueError("Europe PMC depth must be 1..100")
        if source_id is not None:
            if not re.fullmatch(r"[A-Z0-9_]+:[A-Za-z0-9.-]+", source_id):
                raise ValueError("Europe PMC source_id must have the form MED:12345678")
            source, identifier = source_id.split(":", 1)
            query = f"SRC:{source} AND EXT_ID:{identifier}"
        params = {
            "query": f"({query}) AND OPEN_ACCESS:Y",
            "format": "json",
            "resultType": "core",
            "pageSize": k,
        }
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        cache = self.cache_dir / f"{key}.json"
        if cache.exists():
            payload = json.loads(cache.read_text())
        else:
            response = httpx.get(self.endpoint, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            write_json(cache, payload)
        sources = []
        for result in payload.get("resultList", {}).get("result", []):
            sid = f"{result['source']}:{result['id']}"
            if source_id is not None and sid != source_id:
                continue
            text = html.unescape(re.sub(r"<[^>]+>", " ", result.get("abstractText", ""))).strip()
            if text:
                sources.append(
                    Source(
                        source_id=sid,
                        title=result.get("title", "Untitled"),
                        url=f"https://europepmc.org/article/{quote(result['source'])}/{quote(result['id'])}",
                        text=text,
                    ).model_dump()
                )
        return sources


def span_errors(passages, sources):
    """Checks identity and half-open Python character offsets against stored text."""
    lookup = {s["source_id"]: s for s in sources}
    errors = []
    for i, raw in enumerate(passages):
        try:
            span = Span.model_validate(raw)
        except ValueError:
            errors.append(f"passage {i}: malformed span")
            continue
        source = lookup.get(span.source_id)
        if source is None:
            errors.append(f"passage {i}: unknown source")
        elif span.end > len(source["text"]) or span.start >= span.end:
            errors.append(f"passage {i}: invalid offsets")
        elif source["text"][span.start : span.end] != span.quote:
            errors.append(f"passage {i}: quote mismatch")
    return errors
