import base64
import hashlib
import html
import os
import re
import socket
import sqlite3
import sys
import time
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, ClassVar

import feedparser
import httpx2

from app import (
    CFG,
    DEEPL_API_KEY,
    DEEPL_ENDPOINT,
    IOC_RE,
    LIBRETRANSLATE_API_KEY,
    LIBRETRANSLATE_ENDPOINT,
    FeedConfig,
    _render_text_with_pre,
    build_entry_detail_html,
    build_feed_index_html,
    build_translated_feed_xml,
    cache_get,
    cache_key_for_item,
    cache_purge_old,
    cache_put,
    clamp,
    entry_cache_put,
    entry_slug,
    entry_text,
    feed_cache_put,
    feed_status_get,
    feed_status_update,
    full_text_cache_get,
    full_text_cache_put,
    join_with_tokens,
    looks_like_html,
    pick_item_id,
    restore_tokens,
    split_protected,
    text_hash,
)


class _DeepLQuotaExceeded(RuntimeError):
    pass


class _ProviderUnavailable(RuntimeError):
    """No translation provider answers, so trying further items is pointless."""


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(f"[{ts}] {msg}", flush=True)


_LOG_ONCE: set[str] = set()


# Liveness for the container healthcheck (see docker-compose.yml): the file holds
# the Unix time by which the worker promises to write it again. The healthcheck
# fails once that deadline has passed, i.e. the loop is stuck.
HEARTBEAT_FILE = "/tmp/rss-translate-worker.heartbeat"
# Allowance for one step (fetching a feed, translating one item, rendering) or the start of a run.
HEARTBEAT_GRACE_SECONDS = 3600
# feedparser sets no timeout, so without this a hanging source stops the worker.
SOCKET_TIMEOUT_SECONDS = 60


def heartbeat(next_within: float) -> None:
    try:
        tmp = f"{HEARTBEAT_FILE}.tmp"
        with open(tmp, "w") as fh:
            fh.write(f"{time.time() + next_within:.0f}\n")
        os.replace(tmp, HEARTBEAT_FILE)
    except OSError as e:
        log_once(f"heartbeat write failed: {e}")


def heartbeat_ok() -> bool:
    """True while the deadline in HEARTBEAT_FILE has not passed."""
    try:
        with open(HEARTBEAT_FILE) as fh:
            return time.time() <= float(fh.read())
    except OSError, ValueError:
        return False


def log_once(msg: str) -> None:
    if msg in _LOG_ONCE:
        return
    _LOG_ONCE.add(msg)
    log(msg)


class _TextExtractor(HTMLParser):
    _BLOCK_TAGS: ClassVar[set[str]] = {
        "p",
        "div",
        "br",
        "pre",
        "li",
        "ul",
        "ol",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "article",
        "blockquote",
        "dd",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "hr",
        "section",
        "table",
        "tr",
    }

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._in_pre = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "pre":
            self._in_pre = True
            self._newline()
            self._parts.append("[[[PRE]]]")
            self._newline()
        elif tag in self._BLOCK_TAGS:
            self._newline()
        elif tag in ("td", "th"):
            self._add_text(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            self._in_pre = False
            self._newline()
            self._parts.append("[[[/PRE]]]")
            self._newline()
        elif tag in self._BLOCK_TAGS:
            self._newline()

    def handle_data(self, data: str) -> None:
        if self._in_pre:
            self._parts.append(data)
        else:
            self._add_text(re.sub(r"\s+", " ", data))

    def _add_text(self, text: str) -> None:
        """Add text with single spaces, and none at the start of a line."""
        if not self._parts or self._parts[-1][-1:].isspace():
            text = text.lstrip()
        if text:
            self._parts.append(text)

    def _newline(self) -> None:
        if not self._parts:
            return
        if not self._in_pre:
            self._parts[-1] = self._parts[-1].rstrip(" ")
        if self._parts[-1] != "\n":
            self._parts.append("\n")

    def get_text(self) -> str:
        text = "".join(self._parts)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def html_to_text(html: str) -> str:
    if not html:
        return ""
    # Strip script/style blocks first
    html = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>", " ", html)

    # Preserve images as markers; store data URIs to disk and emit URLs.
    def _img_repl(m: re.Match) -> str:
        src = m.group(1)
        if src.startswith("data:image/"):
            name = store_data_image(src)
            if name:
                return f"\n[[[IMGURL:{name}]]]\n"
        return f"\n[[[IMG:{src}]]]\n"

    html = re.sub(
        r'(?is)<img[^>]*?src=["\']([^"\']+)["\'][^>]*>',
        _img_repl,
        html,
    )
    parser = _TextExtractor()
    parser.feed(html)
    return parser.get_text()


def store_data_image(data_uri: str) -> str:
    m = re.search(r"^data:(image/[A-Za-z0-9.+-]+);base64,([A-Za-z0-9+/=]+)$", data_uri)
    if not m:
        return ""
    mime = m.group(1).lower()
    b64 = m.group(2)
    try:
        data = base64.b64decode(b64)
    except ValueError:
        return ""
    ext = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/svg+xml": ".svg",
    }.get(mime, ".bin")
    digest = hashlib.sha256(data).hexdigest()
    name = f"{digest}{ext}"
    os.makedirs(CFG.image_dir, exist_ok=True)
    path = os.path.join(CFG.image_dir, name)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return name


def extract_sections(text: str, headings: list[str]) -> str:
    if not text or not headings:
        return text or ""
    want = {h.strip() for h in headings if h and h.strip()}
    if not want:
        return text

    lines = [ln.strip() for ln in text.splitlines()]
    sections: list[str] = []
    cur_heading = None
    cur_lines: list[str] = []

    def flush() -> None:
        if cur_heading and cur_lines:
            sections.append(cur_heading)
            sections.append("\n".join(cur_lines).strip())

    for ln in lines:
        if not ln:
            if cur_lines:
                cur_lines.append("")
            continue
        if ln in want:
            flush()
            cur_heading = ln
            cur_lines = []
            continue
        if cur_heading:
            cur_lines.append(ln)

    flush()
    return "\n\n".join([s for s in sections if s]).strip() or text


def fetch_full_text(url: str) -> str:
    if not url:
        return ""
    headers = {"User-Agent": "rss-translate-proxy/1.0"}
    with httpx2.Client(
        timeout=CFG.full_content_timeout_seconds, follow_redirects=True
    ) as client:
        r = client.get(url, headers=headers)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        return html_to_text(r.text)


def extract_article_id(entry: Any) -> str:
    link = getattr(entry, "link", None) or entry.get("link") or ""
    guid = getattr(entry, "id", None) or entry.get("guid") or ""
    for candidate in (link, guid):
        if not candidate:
            continue
        m = re.search(r"(\d{5,})", str(candidate))
        if m:
            return m.group(1)
    return ""


def json_path_get(data: Any, path: str) -> Any:
    if not path:
        return None
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def fetch_full_text_via_api(feed_cfg, entry: Any) -> str:
    if not feed_cfg.full_content_api_url_template:
        return ""
    article_id = extract_article_id(entry)
    if not article_id:
        return ""
    url = feed_cfg.full_content_api_url_template.replace("{id}", article_id)
    headers = {"User-Agent": "rss-translate-proxy/1.0"}
    with httpx2.Client(
        timeout=CFG.full_content_timeout_seconds, follow_redirects=True
    ) as client:
        r = client.get(url, headers=headers)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        text = ""
        if feed_cfg.full_content_api_format == "xml":
            # Extract <tag>...</tag> content and unescape HTML entities.
            tags = [
                t.strip()
                for t in (feed_cfg.full_content_api_text_path or "text").split(",")
            ]
            parts = []
            for tag in tags:
                if not tag:
                    continue
                m = re.search(
                    rf"<{tag}>(.*?)</{tag}>",
                    r.text,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if m:
                    parts.append(html.unescape(m.group(1)))
            if not parts:
                return ""
            text = "\n\n".join(parts)
        else:
            data = r.json()
            paths = [
                p.strip()
                for p in (feed_cfg.full_content_api_text_path or "").split(",")
            ]
            parts = []
            for path in paths:
                if not path:
                    continue
                val = json_path_get(data, path)
                if val:
                    parts.append(str(val))
            if not parts:
                return ""
            text = "\n\n".join(parts)
        if feed_cfg.full_content_is_html:
            text = html_to_text(str(text))
        text = extract_sections(text, feed_cfg.full_content_extract_sections or [])
        return str(text)


def deepl_translate_sync(
    texts: list[str], source_lang: str, target_lang: str
) -> list[str]:
    if not DEEPL_API_KEY:
        raise RuntimeError("DEEPL_API_KEY not set")

    headers = {"Authorization": f"DeepL-Auth-Key {DEEPL_API_KEY}"}
    payload: dict[str, Any] = {"text": texts, "target_lang": target_lang}
    if source_lang and source_lang.lower() != "auto":
        payload["source_lang"] = source_lang.upper()

    with httpx2.Client(timeout=30) as client:
        r = client.post(DEEPL_ENDPOINT, json=payload, headers=headers)
        if r.status_code != 200:
            msg = f"DeepL error {r.status_code}: {r.text}"
            if r.status_code == 456 or "Quota exceeded" in r.text:
                raise _DeepLQuotaExceeded(msg)
            raise RuntimeError(msg)

        payload = r.json()
        translations = payload.get("translations", [])
        return [tr.get("text", "") for tr in translations]


def _lt_endpoint() -> str:
    ep = (LIBRETRANSLATE_ENDPOINT or "").strip()
    if not ep:
        raise RuntimeError("LIBRETRANSLATE_ENDPOINT not set")
    if ep.endswith("/translate"):
        return ep
    return ep.rstrip("/") + "/translate"


def _lt_ready(timeout_seconds: int = 180) -> bool:
    base = _lt_endpoint().rsplit("/translate", 1)[0]
    url = base + "/languages"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with httpx2.Client(timeout=5) as client:
                r = client.get(url)
            if r.status_code == 200:
                return True
        except httpx2.HTTPError:
            pass
        time.sleep(2)
    return False


def libretranslate_sync(
    texts: list[str], source_lang: str, target_lang: str
) -> list[str]:
    payload = {
        "q": texts,
        "source": source_lang or "auto",
        "target": target_lang,
        "format": "text",
    }
    if LIBRETRANSLATE_API_KEY:
        payload["api_key"] = LIBRETRANSLATE_API_KEY

    with httpx2.Client(timeout=CFG.lt_timeout_seconds) as client:
        r = client.post(_lt_endpoint(), json=payload)
        if r.status_code != 200:
            raise RuntimeError(f"LibreTranslate error {r.status_code}: {r.text}")

        data = r.json()
        translations = data.get("translatedText")
        if isinstance(translations, list):
            return [t or "" for t in translations]
        # Some servers return a single string for single input
        if isinstance(translations, str):
            return [translations]
        raise RuntimeError("LibreTranslate response missing translatedText")


def _lt_detect(text: str) -> str:
    """Detect the language once for a whole text. With "auto", LibreTranslate
    would decide per chunk, and it returns a chunk it takes for the target
    language untranslated."""
    payload = {"q": text[:5000]}
    if LIBRETRANSLATE_API_KEY:
        payload["api_key"] = LIBRETRANSLATE_API_KEY
    try:
        with httpx2.Client(timeout=CFG.lt_timeout_seconds) as client:
            r = client.post(
                _lt_endpoint().removesuffix("/translate") + "/detect", json=payload
            )
        return str(r.json()[0]["language"])
    except (httpx2.HTTPError, ValueError, LookupError, TypeError) as e:
        log(f"libretranslate language detection failed, using auto: {e}")
        return "auto"


def translate_text(text: str, source_lang: str, target_lang: str) -> tuple[str, str]:
    """Translate one text. Returns (translation, engine that produced it)."""
    provider = (CFG.translation_provider or "deepl").lower()
    if provider == "deepl":
        try:
            return _translate_with_chunking_deepl(
                text, source_lang, target_lang
            ), "deepl"
        except _DeepLQuotaExceeded:
            log_once("deepl quota exceeded; falling back to libretranslate")
        except RuntimeError as e:
            if "DEEPL_API_KEY not set" not in str(e):
                raise
            log_once("deepl key missing; falling back to libretranslate")
    if not _lt_ready():
        raise _ProviderUnavailable(
            "LibreTranslate not ready (languages endpoint timeout)"
        )
    # LibreTranslate expects lower-case language codes like 'uk' and 'en'
    lt_source = (source_lang or "auto").lower()
    if lt_source == "auto":
        lt_source = _lt_detect(text)
    return (
        _translate_with_chunking(text, lt_source, target_lang.lower()),
        "libretranslate",
    )


def _chunk_text(
    text: str, limit: int, size_of: Callable[[str], int] = len
) -> list[str]:
    """Split text at line breaks into chunks of at most `limit`.

    Joining the chunks with a newline gives back the exact input. A single line
    longer than the limit is kept whole.
    """
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for line in text.split("\n"):
        add = size_of(line) + 1
        if buf and size + add > limit:
            parts.append("\n".join(buf))
            buf = []
            size = 0
        buf.append(line)
        size += add
    parts.append("\n".join(buf))
    return parts


def _chunk_text_bytes(text: str, limit_bytes: int, overhead: int = 400) -> list[str]:
    return _chunk_text(text, limit_bytes - overhead, lambda s: len(s.encode("utf-8")))


def _translate_chunks(
    chunks: list[str], engine: str, translate: Callable[[str], list[str]]
) -> str:
    out: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        if not chunk.strip():
            out.append(chunk)
            continue
        if len(chunks) > 1:
            log(f"{engine} chunk {i}/{len(chunks)} len={len(chunk)}")
        translated = translate(chunk)
        if len(translated) != 1:
            raise RuntimeError(f"{engine} returned {len(translated)} texts for 1")
        out.append(translated[0])
    return "\n".join(out)


def _translate_with_chunking(text: str, source_lang: str, target_lang: str) -> str:
    return _translate_chunks(
        _chunk_text(text, CFG.lt_chunk_chars),
        "libretranslate",
        lambda chunk: libretranslate_sync([chunk], source_lang, target_lang),
    )


def _translate_with_chunking_deepl(
    text: str, source_lang: str, target_lang: str
) -> str:
    # DeepL request limit is 128KiB; keep a safe byte budget
    return _translate_chunks(
        _chunk_text_bytes(text, limit_bytes=CFG.deepl_chunk_bytes),
        "deepl",
        lambda chunk: deepl_translate_sync([chunk], source_lang, target_lang),
    )


_LETTER_RE = re.compile(r"[^\W\d_]")


def translate_lines(
    lines: list[str], source_lang: str, target_lang: str
) -> tuple[list[str], str]:
    """Translate lines, keeping their number, indentation, IOCs and markers.

    Lines without words and [[[PRE]]] blocks (code, commands, IOC lists) are
    kept as they are. What the translator returns is checked: if it changed the
    number of lines or lost a protected part, smaller pieces are translated so
    that nothing can go missing. Returns (lines, engine).
    """
    engines: set[str] = set()

    def send(text: str) -> str:
        translated, engine = translate_text(text, source_lang, target_lang)
        engines.update(engine.split("+"))
        return translated

    def send_piece(text: str) -> str:
        core = text.strip()
        if not _LETTER_RE.search(core):
            return text
        start = text.index(core)
        translated = " ".join(send(core).split()) or core
        return text[:start] + translated + text[start + len(core) :]

    out = list(lines)
    todo: list[tuple[int, list[str], list[str]]] = []
    in_pre = False
    for i, line in enumerate(lines):
        if "[[[PRE]]]" in line:
            in_pre = True
        if not in_pre:
            texts, protected = split_protected(line.strip(), CFG.preserve_iocs)
            if any(_LETTER_RE.search(t) for t in texts):
                todo.append((i, texts, protected))
        if "[[[/PRE]]]" in line:
            in_pre = False
    if not todo:
        return out, "none"

    sources = [join_with_tokens(texts) for _, texts, _ in todo]
    results = send("\n".join(sources)).split("\n")
    if len(results) != len(sources):
        log("translator changed the number of lines; translating line by line")
        results = [send_piece(source) for source in sources]

    for (i, texts, protected), result in zip(todo, results, strict=True):
        translated = restore_tokens(result.strip(), protected)
        if translated is None:
            log("translator lost a protected part; translating around it")
            pieces = [send_piece(t) for t in texts]
            translated = pieces[0] + "".join(
                part + piece for part, piece in zip(protected, pieces[1:], strict=True)
            )
        line = lines[i]
        indent = line[: len(line) - len(line.lstrip())]
        out[i] = indent + (translated or line.strip())
    return out, "+".join(sorted(engines))


def translation_usable(row: dict[str, Any], title: str, desc: str) -> bool:
    """False for a cached translation that an older version damaged."""
    if row.get("revision") is not None:
        return True
    if "libretranslate" in row["engine"]:
        return False
    # Rows from before #131 always say "deepl", so look at the text itself:
    # leftover markers (ZZZMARKER0ZZZ) or missing IOCs.
    source = f"{title}\n{desc}"
    result = f"{row['translated_title']}\n{row['translated_desc']}"
    if re.search(r"ZZ|\u0417\u0417\u0417", result) and "ZZ" not in source:
        return False
    return not CFG.preserve_iocs or all(
        m.group(0) in result for m in IOC_RE.finditer(source)
    )


def _translate_item(
    feed_id: str, title: str, desc: str, source_lang: str, target_lang: str
) -> tuple[str, str, str]:
    """Translate one item with retries. Returns (title, description, engine)."""
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            # Together, so that the language of a short title is detected from
            # the whole article.
            lines, engine = translate_lines(
                [" ".join(title.split()), *desc.split("\n")], source_lang, target_lang
            )
            return lines[0], "\n".join(lines[1:]), engine
        except Exception as e:
            msg = str(e)
            retryable = isinstance(e, _ProviderUnavailable) or any(
                frag in msg.lower() for frag in ("timed out", "connection refused")
            )
            if not retryable or attempt == max_attempts:
                raise
            log(
                f"feed={feed_id} translation retry {attempt}/{max_attempts} after error: {msg}"
            )
            time.sleep(10)
    raise AssertionError("unreachable")


# Raise this when a code change alters text extraction or rendering, so that
# cached articles and unchanged (HTTP 304) feeds are processed again.
CONTENT_REVISION = "4"


def get_full_text(feed_cfg: FeedConfig, entry: Any, link: str) -> str:
    """The article text, fetched again only when the feed entry or the feed's
    config changes, or after cache.refresh_seconds."""
    updated = str(entry.get("updated") or entry.get("published") or "")
    key = text_hash(CONTENT_REVISION, repr(feed_cfg), link, *entry_text(entry), updated)
    cached = full_text_cache_get(CFG.sqlite_path, key)
    if cached and time.time() - cached[0] < CFG.refresh_seconds:
        return cached[1]
    try:
        if feed_cfg.full_content_api_url_template:
            text = fetch_full_text_via_api(feed_cfg, entry)
        else:
            text = fetch_full_text(link)
    except Exception as e:
        if not cached:
            raise
        log(f"feed={feed_cfg.id} full-content fetch failed, using cached text: {e}")
        return cached[1]
    if text:
        full_text_cache_put(CFG.sqlite_path, key, text)
    return text


def _feed_fingerprint(feed_cfg: FeedConfig) -> str:
    """Changes with any setting that affects what a feed renders to."""
    return text_hash(
        CONTENT_REVISION,
        repr(feed_cfg),
        CFG.render_version,
        CFG.original_mode,
        CFG.base_url,
        str(CFG.max_chars_per_item),
        str(CFG.preserve_iocs),
    )


def translate_feed(feed_cfg: FeedConfig) -> int:
    """Translate and render one feed. Returns the number of new translations;
    raises if the source can't be fetched or parsed."""
    log(f"feed={feed_cfg.id} fetch start url={feed_cfg.source_url}")
    now = int(time.time())
    status = feed_status_get(CFG.sqlite_path, feed_cfg.id)
    fingerprint = _feed_fingerprint(feed_cfg)
    # Ask the source for changes only if the last run rendered everything with
    # the same settings. Still do a full run every refresh_seconds, to pick up
    # edited articles and to renew entry pages before the TTL purges them.
    max_age = min(CFG.refresh_seconds, CFG.ttl_seconds // 2)
    conditional = (
        status.get("fingerprint") == fingerprint
        and now - (status.get("rendered_at") or 0) < max_age
    )
    parsed = feedparser.parse(
        feed_cfg.source_url,
        etag=status.get("etag") if conditional else None,
        modified=status.get("modified") if conditional else None,
    )
    http_status = parsed.get("status", 200)
    if http_status == 304:
        log(f"feed={feed_cfg.id} not modified")
        feed_status_update(
            CFG.sqlite_path, feed_cfg.id, checked_at=now, success_at=now, error=None
        )
        return 0
    if http_status >= 400:
        raise RuntimeError(f"source returned HTTP {http_status}")
    if parsed.bozo and not parsed.entries:
        raise RuntimeError(f"fetch/parse failed: {parsed.bozo_exception}")

    entries = parsed.entries[: feed_cfg.item_limit]
    log(f"feed={feed_cfg.id} entries={len(entries)} item_limit={feed_cfg.item_limit}")

    problems: list[str] = []
    to_translate: list[tuple[int, str, str, str]] = []
    # (index, item_id, src_hash, cache_key)

    original_title: dict[int, str] = {}
    original_desc: dict[int, str] = {}
    original_desc_html: dict[int, str] = {}
    original_link: dict[int, str] = {}
    clamped_title: dict[int, str] = {}
    clamped_desc: dict[int, str] = {}
    item_ids: dict[int, str] = {}

    for idx, entry in enumerate(entries):
        item_id = pick_item_id(entry)
        item_ids[idx] = item_id
        title, desc = entry_text(entry)
        link = getattr(entry, "link", None) or entry.get("link") or ""

        # What the feed shows as the original: the source's own HTML, or the
        # rendered article text.
        desc_for_feed = desc
        if looks_like_html(desc):
            desc = html_to_text(desc)

        if feed_cfg.fetch_full_content and link:
            try:
                full_text = get_full_text(feed_cfg, entry, str(link))
                if full_text:
                    log(
                        f"feed={feed_cfg.id} full-content len={len(full_text)} id={item_id}"
                    )
                    desc = full_text
                    desc_for_feed = _render_text_with_pre(full_text)
            except Exception as e:  # noqa: BLE001 - best-effort fetch, log and keep going
                log(f"feed={feed_cfg.id} full-content fetch failed: {e}")
                problems.append(f"full-content fetch failed: {e}")

        original_title[idx] = title
        original_desc[idx] = desc_for_feed
        # Escaped, so the HTML page never embeds untrusted markup directly.
        original_desc_html[idx] = _render_text_with_pre(desc)
        original_link[idx] = str(link) if link else ""

        title = clamp(title, CFG.max_chars_per_item)
        desc = clamp(desc, CFG.max_chars_per_item)
        clamped_title[idx] = title
        clamped_desc[idx] = desc

        src_h = text_hash(title, desc)
        ckey = cache_key_for_item(feed_cfg.id, item_id, src_h, feed_cfg.target_lang)

        cached = cache_get(CFG.sqlite_path, ckey)
        if cached and translation_usable(cached, title, desc):
            log(f"feed={feed_cfg.id} cache hit id={item_id}")
            continue
        log(f"feed={feed_cfg.id} cache miss id={item_id}")

        to_translate.append((idx, item_id, src_h, ckey))

    written = 0
    if to_translate:
        log(
            f"feed={feed_cfg.id} translate items={len(to_translate)} provider={CFG.translation_provider}"
        )
    for k, (idx, item_id, src_h, ckey) in enumerate(to_translate, start=1):
        log(f"feed={feed_cfg.id} translate item {k}/{len(to_translate)} id={item_id}")
        heartbeat(HEARTBEAT_GRACE_SECONDS)
        # Cache each item as soon as it is done, so that a later failure doesn't
        # throw away (and pay again for) finished translations.
        try:
            t_title, t_desc, engine = _translate_item(
                feed_cfg.id,
                clamped_title[idx],
                clamped_desc[idx],
                feed_cfg.source_lang,
                feed_cfg.target_lang,
            )
            cache_put(
                CFG.sqlite_path,
                ckey,
                engine=engine,
                target_lang=feed_cfg.target_lang,
                src_hash=src_h,
                translated_title=t_title,
                translated_desc=t_desc,
            )
            written += 1
        except _ProviderUnavailable as e:
            log(f"feed={feed_cfg.id} translation stopped: {e}")
            problems.append(f"translation stopped: {e}")
            break
        except Exception as e:  # noqa: BLE001 - one bad item shouldn't block the rest
            log(f"feed={feed_cfg.id} translation failed id={item_id}: {e}")
            problems.append(f"translation failed: {e}")

    # Build feed XML from cached translations only and store it
    translated_title: dict[int, str] = {}
    translated_desc: dict[int, str] = {}
    for idx, entry in enumerate(entries):
        item_id = pick_item_id(entry)
        title = clamped_title.get(idx, "") or original_title.get(idx, "")
        desc = clamped_desc.get(idx, "")

        src_h = text_hash(title, desc)
        ckey = cache_key_for_item(feed_cfg.id, item_id, src_h, feed_cfg.target_lang)

        cached = cache_get(CFG.sqlite_path, ckey)
        if not cached:
            continue
        translated_title[idx] = cached.get("translated_title") or ""
        translated_desc[idx] = cached.get("translated_desc") or ""

    entry_slugs = {idx: entry_slug(item_ids[idx]) for idx in translated_title}

    xml_bytes = build_translated_feed_xml(
        feed_cfg,
        entries,
        translated_title,
        translated_desc,
        original_title,
        original_desc,
        original_link,
    )
    index_html = build_feed_index_html(
        feed_cfg,
        entries,
        translated_title,
        translated_desc,
        original_title,
        original_link,
        entry_slugs,
    )
    feed_cache_put(CFG.sqlite_path, feed_cfg.id, xml_bytes.decode("utf-8"), index_html)

    for idx, slug in entry_slugs.items():
        link = original_link.get(idx, "") or (
            getattr(entries[idx], "link", None) or entries[idx].get("link") or ""
        )
        entry_html = build_entry_detail_html(
            feed_cfg,
            translated_title.get(idx, ""),
            translated_desc.get(idx, ""),
            original_title.get(idx, ""),
            original_desc_html.get(idx, ""),
            str(link),
        )
        entry_cache_put(CFG.sqlite_path, feed_cfg.id, slug, entry_html)

    result: dict[str, Any] = {"checked_at": now, "item_count": len(translated_title)}
    if problems:
        # No fingerprint: the next run must not stop at "not modified".
        result |= {
            "error": _error_summary(problems),
            "fingerprint": None,
        }
    else:
        result |= {
            "error": None,
            "success_at": now,
            "rendered_at": now,
            "fingerprint": fingerprint,
            "etag": parsed.get("etag"),
            "modified": parsed.get("modified"),
        }
    feed_status_update(CFG.sqlite_path, feed_cfg.id, **result)
    return written


def _error_summary(problems: list[str]) -> str:
    more = f" (and {len(problems) - 1} more)" if len(problems) > 1 else ""
    return clamp(problems[0], 300) + more


def _record_feed_error(feed_id: str, error: str) -> None:
    try:
        feed_status_update(
            CFG.sqlite_path,
            feed_id,
            checked_at=int(time.time()),
            error=clamp(error, 300),
        )
    except sqlite3.Error as e:
        log(f"feed={feed_id} status write failed: {e}")


def run_once() -> None:
    # Purge old cache opportunistically
    if CFG.cache_purge_enabled:
        try:
            cache_purge_old(CFG.sqlite_path, CFG.ttl_seconds)
        except Exception as e:  # noqa: BLE001 - opportunistic purge, don't abort the run
            log(f"cache purge failed: {e}")
    else:
        log("cache purge disabled")

    total = 0
    for f in CFG.feeds:
        try:
            written = translate_feed(f)
        except Exception as e:  # noqa: BLE001 - one bad feed shouldn't stop the rest
            log(f"feed={f.id} failed: {type(e).__name__}: {e}")
            _record_feed_error(f.id, f"{type(e).__name__}: {e}")
            written = 0
        total += written
        log(f"feed={f.id} translated={written}")
        heartbeat(HEARTBEAT_GRACE_SECONDS)

    log(f"run complete translated_total={total}")


def main() -> None:
    socket.setdefaulttimeout(SOCKET_TIMEOUT_SECONDS)
    log(f"worker started poll_seconds={CFG.poll_seconds}")
    while True:
        heartbeat(HEARTBEAT_GRACE_SECONDS)
        run_once()
        sleep_s = max(1, CFG.poll_seconds)
        heartbeat(sleep_s + HEARTBEAT_GRACE_SECONDS)
        time.sleep(sleep_s)


if __name__ == "__main__":
    # Container healthcheck entry point. Kept as plain argv words because
    # podman-compose rewrites a compose CMD list into a shell string and
    # mangles quotes/parentheses in it.
    if sys.argv[1:] == ["--healthcheck"]:
        sys.exit(0 if heartbeat_ok() else 1)
    main()
