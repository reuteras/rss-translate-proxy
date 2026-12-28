import calendar
import hashlib
import html
import mimetypes
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from feedgen.feed import FeedGenerator

DEEPL_ENDPOINT = os.environ.get(
    "DEEPL_ENDPOINT", "https://api-free.deepl.com/v2/translate"
)
LIBRETRANSLATE_ENDPOINT = os.environ.get(
    "LIBRETRANSLATE_ENDPOINT", "https://libretranslate.com/translate"
)
LIBRETRANSLATE_API_KEY = os.environ.get("LIBRETRANSLATE_API_KEY", "").strip()


# ----------------------------
# Config
# ----------------------------
@dataclass
class FeedConfig:
    id: str
    name: str
    source_url: str
    source_lang: str = "auto"
    target_lang: str = "EN"
    item_limit: int = 30
    fetch_full_content: bool = False
    full_content_api_url_template: str = ""
    full_content_api_text_path: str = ""
    full_content_is_html: bool = True
    full_content_api_format: str = "json"
    full_content_extract_sections: list[str] | None = None


@dataclass
class AppConfig:
    host: str
    port: int
    base_url: str
    translation_provider: str
    source_lang: str
    target_lang: str
    max_chars_per_item: int
    preserve_iocs: bool
    poll_seconds: int
    fetch_full_content: bool
    original_mode: str
    full_content_timeout_seconds: int
    sqlite_path: str
    ttl_seconds: int
    refresh_seconds: int
    cache_purge_enabled: bool
    image_dir: str
    lt_chunk_chars: int
    lt_timeout_seconds: int
    deepl_chunk_bytes: int
    render_version: str
    feeds: list[FeedConfig]


def load_config(path: str = "config.yaml") -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    server = cfg.get("server", {})
    translation = cfg.get("translation", {})
    cache = cfg.get("cache", {})
    source_lang = str(translation.get("source_lang", "auto")).lower()
    target_lang = str(translation.get("target_lang", "EN")).upper()

    feeds_cfg = []
    for fcfg in cfg.get("feeds", []):
        feeds_cfg.append(
            FeedConfig(
                id=str(fcfg["id"]).strip(),
                name=str(fcfg.get("name", fcfg["id"])).strip(),
                source_url=str(fcfg["source_url"]).strip(),
                source_lang=str(fcfg.get("source_lang", source_lang)).strip().lower(),
                target_lang=str(fcfg.get("target_lang", target_lang)).strip().upper(),
                item_limit=int(fcfg.get("item_limit", 30)),
                fetch_full_content=bool(
                    fcfg.get(
                        "fetch_full_content",
                        translation.get("fetch_full_content", False),
                    )
                ),
                full_content_api_url_template=str(
                    fcfg.get("full_content_api_url_template", "")
                ).strip(),
                full_content_api_text_path=str(
                    fcfg.get("full_content_api_text_path", "")
                ).strip(),
                full_content_is_html=bool(fcfg.get("full_content_is_html", True)),
                full_content_api_format=str(fcfg.get("full_content_api_format", "json"))
                .strip()
                .lower(),
                full_content_extract_sections=list(
                    fcfg.get("full_content_extract_sections", []) or []
                ),
            )
        )

    return AppConfig(
        host=str(server.get("host", "0.0.0.0")),
        port=int(server.get("port", 8086)),
        base_url=str(server.get("base_url", "")).rstrip("/"),
        translation_provider=str(translation.get("provider", "deepl")).lower(),
        source_lang=source_lang,
        target_lang=target_lang,
        max_chars_per_item=int(translation.get("max_chars_per_item", 15000)),
        preserve_iocs=bool(translation.get("preserve_iocs", True)),
        poll_seconds=int(translation.get("poll_seconds", 60 * 60)),
        fetch_full_content=bool(translation.get("fetch_full_content", False)),
        original_mode=str(translation.get("original_mode", "text")).lower(),
        full_content_timeout_seconds=int(
            translation.get("full_content_timeout_seconds", 20)
        ),
        sqlite_path=str(cache.get("sqlite_path", "data/cache.sqlite3")),
        ttl_seconds=int(cache.get("ttl_seconds", 60 * 60 * 24 * 30)),
        refresh_seconds=int(cache.get("refresh_seconds", 60 * 60 * 24)),
        cache_purge_enabled=bool(cache.get("purge_enabled", True)),
        image_dir=str(cache.get("image_dir", "data/images")),
        lt_chunk_chars=int(translation.get("lt_chunk_chars", 2000)),
        lt_timeout_seconds=int(translation.get("lt_timeout_seconds", 180)),
        deepl_chunk_bytes=int(translation.get("deepl_chunk_bytes", 120000)),
        render_version=str(cache.get("render_version", "v1")),
        feeds=feeds_cfg,
    )


CFG = load_config()
DEEPL_API_KEY = os.environ.get("DEEPL_API_KEY", "").strip()
if not DEEPL_API_KEY and CFG.translation_provider == "deepl":
    print("WARNING: DEEPL_API_KEY is not set. Falling back to LibreTranslate.")
if not LIBRETRANSLATE_API_KEY and CFG.translation_provider == "libretranslate":
    print("WARNING: LIBRETRANSLATE_API_KEY is not set. Translation requests may fail.")


# ----------------------------
# Cache (SQLite)
# ----------------------------
def ensure_db(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with sqlite3.connect(path) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS translations (
                cache_key TEXT PRIMARY KEY,
                created_at INTEGER NOT NULL,
                engine TEXT NOT NULL,
                target_lang TEXT NOT NULL,
                src_hash TEXT NOT NULL,
                translated_title TEXT,
                translated_desc TEXT
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS feed_cache (
                feed_id TEXT PRIMARY KEY,
                updated_at INTEGER NOT NULL,
                xml TEXT NOT NULL,
                html TEXT
            )
            """
        )
        existing_cols = {
            row[1] for row in con.execute("PRAGMA table_info(feed_cache)").fetchall()
        }
        if "html" not in existing_cols:
            con.execute("ALTER TABLE feed_cache ADD COLUMN html TEXT")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS entry_cache (
                feed_id TEXT NOT NULL,
                slug TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                html TEXT NOT NULL,
                PRIMARY KEY (feed_id, slug)
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS full_text_cache (
                cache_key TEXT PRIMARY KEY,
                fetched_at INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS feed_status (
                feed_id TEXT PRIMARY KEY,
                checked_at INTEGER,
                success_at INTEGER,
                rendered_at INTEGER,
                item_count INTEGER,
                error TEXT,
                fingerprint TEXT,
                etag TEXT,
                modified TEXT
            )
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_created_at ON translations(created_at)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_entry_updated_at ON entry_cache(updated_at)"
        )
        con.commit()


def cache_get(path: str, cache_key: str) -> dict[str, Any] | None:
    with sqlite3.connect(path) as con:
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT * FROM translations WHERE cache_key = ?", (cache_key,)
        ).fetchone()
        return dict(row) if row else None


def cache_put(
    path: str,
    cache_key: str,
    engine: str,
    target_lang: str,
    src_hash: str,
    translated_title: str,
    translated_desc: str,
) -> None:
    now = int(time.time())
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO translations
            (cache_key, created_at, engine, target_lang, src_hash, translated_title, translated_desc)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                now,
                engine,
                target_lang,
                src_hash,
                translated_title,
                translated_desc,
            ),
        )
        con.commit()


def feed_cache_get(path: str, feed_id: str) -> str | None:
    cache_id = f"{feed_id}|{CFG.render_version}"
    with sqlite3.connect(path) as con:
        row = con.execute(
            "SELECT xml FROM feed_cache WHERE feed_id = ?", (cache_id,)
        ).fetchone()
        return row[0] if row else None


def feed_cache_get_html(path: str, feed_id: str) -> str | None:
    cache_id = f"{feed_id}|{CFG.render_version}"
    with sqlite3.connect(path) as con:
        row = con.execute(
            "SELECT html FROM feed_cache WHERE feed_id = ?", (cache_id,)
        ).fetchone()
        return row[0] if row and row[0] else None


def feed_cache_put(path: str, feed_id: str, xml: str, html_content: str) -> None:
    now = int(time.time())
    cache_id = f"{feed_id}|{CFG.render_version}"
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO feed_cache (feed_id, updated_at, xml, html)
            VALUES (?, ?, ?, ?)
            """,
            (cache_id, now, xml, html_content),
        )
        con.commit()


def entry_cache_get_html(path: str, feed_id: str, slug: str) -> str | None:
    cache_id = f"{feed_id}|{CFG.render_version}"
    with sqlite3.connect(path) as con:
        row = con.execute(
            "SELECT html FROM entry_cache WHERE feed_id = ? AND slug = ?",
            (cache_id, slug),
        ).fetchone()
        return row[0] if row else None


def entry_cache_put(path: str, feed_id: str, slug: str, html_content: str) -> None:
    now = int(time.time())
    cache_id = f"{feed_id}|{CFG.render_version}"
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO entry_cache (feed_id, slug, updated_at, html)
            VALUES (?, ?, ?, ?)
            """,
            (cache_id, slug, now, html_content),
        )
        con.commit()


def full_text_cache_get(path: str, cache_key: str) -> tuple[int, str] | None:
    """Returns (fetched_at, text)."""
    with sqlite3.connect(path) as con:
        return con.execute(
            "SELECT fetched_at, text FROM full_text_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()


def full_text_cache_put(path: str, cache_key: str, text: str) -> None:
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO full_text_cache (cache_key, fetched_at, text)
            VALUES (?, ?, ?)
            """,
            (cache_key, int(time.time()), text),
        )
        con.commit()


def feed_status_get(path: str, feed_id: str) -> dict[str, Any]:
    with sqlite3.connect(path) as con:
        con.row_factory = sqlite3.Row
        row = con.execute(
            "SELECT * FROM feed_status WHERE feed_id = ?", (feed_id,)
        ).fetchone()
        return dict(row) if row else {}


def feed_status_update(path: str, feed_id: str, **fields: Any) -> None:
    """Set the given feed_status columns and leave the others as they are."""
    row = {**feed_status_get(path, feed_id), **fields, "feed_id": feed_id}
    with sqlite3.connect(path) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO feed_status
            (feed_id, checked_at, success_at, rendered_at, item_count, error,
             fingerprint, etag, modified)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feed_id,
                row.get("checked_at"),
                row.get("success_at"),
                row.get("rendered_at"),
                row.get("item_count"),
                row.get("error"),
                row.get("fingerprint"),
                row.get("etag"),
                row.get("modified"),
            ),
        )
        con.commit()


def cache_purge_old(path: str, ttl_seconds: int) -> None:
    cutoff = int(time.time()) - ttl_seconds
    with sqlite3.connect(path) as con:
        con.execute("DELETE FROM translations WHERE created_at < ?", (cutoff,))
        con.execute("DELETE FROM entry_cache WHERE updated_at < ?", (cutoff,))
        con.execute("DELETE FROM full_text_cache WHERE fetched_at < ?", (cutoff,))
        con.commit()


ensure_db(CFG.sqlite_path)


# ----------------------------
# IOC/indicator preservation
# ----------------------------
IOC_PATTERNS = [
    # URLs; stop before "]]]", which ends an image marker
    r"https?://(?:(?!\]\]\])[^\s<>\"])+",
    # CVE IDs
    r"\bCVE-\d{4}-\d{4,7}\b",
    # Hex hashes (md5/sha1/sha256 etc. simple heuristic)
    r"\b[a-fA-F0-9]{32}\b",
    r"\b[a-fA-F0-9]{40}\b",
    r"\b[a-fA-F0-9]{64}\b",
    # IPv4
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    # email
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
]


def protect_iocs(text: str) -> tuple[str, dict[str, str]]:
    """
    Replace IOCs with tokens so translation engines are less likely to mangle them.
    Returns protected_text, token_map.
    """
    token_map: dict[str, str] = {}
    if not text:
        return text, token_map

    combined = re.compile("|".join(f"({p})" for p in IOC_PATTERNS))
    i = 0

    def repl(m: re.Match) -> str:
        nonlocal i
        original = m.group(0)
        token = f"__IOC_{i}__"
        token_map[token] = original
        i += 1
        return token

    return combined.sub(repl, text), token_map


def restore_iocs(text: str, token_map: dict[str, str]) -> str:
    if not text or not token_map:
        return text
    for token, original in token_map.items():
        text = text.replace(token, original)
    return text


# ----------------------------
# RSS -> RSS
# ----------------------------
def text_hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update((p or "").encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()


def cache_key_for_item(
    feed_id: str, guid_or_link: str, src_hash: str, target_lang: str
) -> str:
    return hashlib.sha256(
        f"{feed_id}|{guid_or_link}|{src_hash}|{target_lang}".encode()
    ).hexdigest()


ENTRY_SLUG_RE = re.compile(r"^[0-9a-f]{16}$")


def entry_slug(item_id: str) -> str:
    return hashlib.sha256((item_id or "").encode("utf-8", errors="ignore")).hexdigest()[
        :16
    ]


def pick_item_id(entry: Any) -> str:
    # Prefer GUID/id; fallback to link; else title+published
    for k in ("id", "guid", "link"):
        v = getattr(entry, k, None) or entry.get(k)
        if v:
            return str(v)
    title = getattr(entry, "title", "") or entry.get("title", "")
    published = getattr(entry, "published", "") or entry.get("published", "")
    return f"{title}|{published}"


# Known tags only, so that plain text like "vector<int>" doesn't count as HTML.
_HTML_TAG_RE = re.compile(
    r"</?(?:a|article|b|blockquote|br|code|dd|div|dl|dt|em|figcaption|figure|font|"
    r"h[1-6]|hr|i|iframe|img|li|ol|p|pre|script|section|small|span|strong|style|"
    r"sub|sup|table|tbody|td|th|thead|tr|u|ul)(?:\s[^>]*)?/?>",
    re.IGNORECASE,
)


def looks_like_html(text: str) -> bool:
    return bool(_HTML_TAG_RE.search(text or ""))


def entry_text(entry: Any) -> tuple[str, str]:
    title = (getattr(entry, "title", "") or entry.get("title", "") or "").strip()

    # Prefer summary/description
    desc = (getattr(entry, "summary", "") or entry.get("summary", "") or "").strip()
    if not desc:
        desc = (entry.get("description", "") or "").strip()

    # Some feeds use content[]
    if not desc and entry.get("content"):
        try:
            desc = (entry["content"][0].get("value") or "").strip()
        except KeyError, IndexError, AttributeError, TypeError:
            pass

    # Unescape entities in plain or double-escaped text. In real HTML they must
    # stay: "&lt;script&gt;" is text there, and unescaping makes it a tag.
    title = html.unescape(title)
    if not looks_like_html(desc):
        desc = html.unescape(desc)
    return title, desc


def clamp(text: str, max_chars: int) -> str:
    if text is None:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def protect_breaks(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n")
    # Preserve paragraph and line breaks through translation.
    text = text.replace("\n\n", "\n<<<PARA>>>\n")
    text = text.replace("\n", "\n<<<LINE>>>\n")
    return text


def restore_breaks(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s*<<<PARA>>>\s*", "\n\n", text)
    text = re.sub(r"\s*<<<LINE>>>\s*", "\n", text)
    return text


def protect_markers(text: str) -> tuple[str, dict[str, str]]:
    if not text:
        return "", {}
    tokens: dict[str, str] = {}

    def make_token() -> str:
        return f"ZZZMARKER{len(tokens)}ZZZ"

    def repl_data_uri(m: re.Match) -> str:
        key = make_token()
        tokens[key] = m.group(0)
        return key

    # Strip large data URIs before translation, restore later.
    text = re.sub(
        r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+",
        repl_data_uri,
        text,
    )

    def repl(m: re.Match) -> str:
        key = make_token()
        tokens[key] = m.group(0)
        return key

    text = re.sub(
        r"\[\[\[(?:/)?PRE\]\]\]|\[\[\[IMGURL:.*?\]\]\]|\[\[\[IMG:.*?\]\]\]|<<<(?:PARA|LINE)>>>|__IOC_\d+__",
        repl,
        text,
    )
    return text, tokens


def restore_markers(text: str, tokens: dict[str, str]) -> str:
    if not text or not tokens:
        return text or ""

    # Replace robustly even if translation has added spaces or underscores.
    def replace_marker(match: re.Match) -> str:
        idx = match.group(1)
        key = f"ZZZMARKER{idx}ZZZ"
        return tokens.get(key, match.group(0))

    text = re.sub(
        r"Z\s*Z\s*Z\s*M\s*A\s*R\s*K\s*E\s*R\s*(\d+)\s*Z\s*Z\s*Z",
        replace_marker,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"M\s*A\s*R\s*K\s*E\s*R\s*[_\s]*?(\d+)",
        replace_marker,
        text,
        flags=re.IGNORECASE,
    )
    for key, val in tokens.items():
        text = text.replace(key, val)
    return text


def _render_text_with_pre(text: str, headings: list[str] | None = None) -> str:
    if not text:
        return ""
    heading_set = {h.strip() for h in (headings or []) if h and h.strip()}
    pre_start = "[[[PRE]]]"
    pre_end = "[[[/PRE]]]"

    def render_nonpre(chunk: str, out: list[str]) -> None:
        if not chunk:
            return
        chunk = chunk.replace(pre_start, "").replace(pre_end, "")
        paras = [p for p in re.split(r"\n{2,}", chunk.strip()) if p.strip()]
        for p in paras:
            p = p.strip()
            if p in heading_set:
                out.append("<h3>")
                out.append(html.escape(p))
                out.append("</h3>")
                continue
            if p.endswith(":") and len(p) <= 80 and "\n" not in p:
                out.append("<p><strong>")
                out.append(html.escape(p))
                out.append("</strong></p>")
                continue
            out.append("<p>")
            out.append(html.escape(p).replace("\n", "<br/>"))
            out.append("</p>")

    rendered: list[str] = []
    i = 0
    while i < len(text):
        next_pre = text.find(pre_start, i)
        next_img = re.search(r"\[\[\[IMGURL:.*?\]\]\]|\[\[\[IMG:.*?\]\]\]", text[i:])
        next_img_idx = (i + next_img.start()) if next_img else -1

        # Determine next marker position
        candidates = [pos for pos in (next_pre, next_img_idx) if pos != -1]
        if not candidates:
            render_nonpre(text[i:], rendered)
            break
        next_pos = min(candidates)

        # Render text before the marker
        render_nonpre(text[i:next_pos], rendered)

        if next_pos == next_pre:
            end = text.find(pre_end, next_pre + len(pre_start))
            if end == -1:
                # Unmatched pre; drop marker and continue
                i = next_pre + len(pre_start)
                continue
            pre_body = text[next_pre + len(pre_start) : end]
            rendered.append("<pre>")
            rendered.append(html.escape(pre_body.strip("\n")))
            rendered.append("</pre>")
            i = end + len(pre_end)
        else:
            m = re.match(
                r"\[\[\[IMGURL:(.*?)\]\]\]|\[\[\[IMG:(.*?)\]\]\]",
                text[next_pos:],
            )
            if not m:
                i = next_pos + 1
                continue
            name = m.group(1)
            src = m.group(2)
            if name:
                base = CFG.base_url or ""
                url = f"{base}/images/{name}" if base else f"/images/{name}"
                rendered.append(f'<img src="{html.escape(url)}"/>')
            elif src:
                rendered.append(f'<img src="{html.escape(src)}"/>')
            i = next_pos + m.end(0)

    return "\n".join(rendered).strip()


def _entry_datetime(entry: Any) -> datetime | None:
    """The entry's publication (else update) time; feedparser gives UTC tuples."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    try:
        return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC)
    except ValueError, OverflowError, OSError:
        return None


def build_translated_feed_xml(
    feed_cfg: FeedConfig,
    entries: list[Any],
    translated_title: dict[int, str],
    translated_desc: dict[int, str],
    original_title: dict[int, str],
    original_desc: dict[int, str],
    original_link: dict[int, str],
) -> bytes:
    fg = FeedGenerator()
    fg.title(feed_cfg.name)
    fg.link(href=feed_cfg.source_url, rel="alternate")
    fg.description(f"Translated to {feed_cfg.target_lang} from: {feed_cfg.source_url}")
    fg.language(feed_cfg.target_lang.lower())

    for idx, entry in enumerate(entries):
        t_title = translated_title.get(idx, "")
        t_desc = translated_desc.get(idx, "")
        if not t_title and not t_desc:
            continue

        item_title = original_title.get(idx, "")
        item_desc = original_desc.get(idx, "")
        item_link = original_link.get(idx, "")

        # feedgen prepends by default, which would reverse the source order.
        fe = fg.add_entry(order="append")
        fe.id(pick_item_id(entry))

        link = (
            item_link
            or getattr(entry, "link", None)
            or entry.get("link")
            or feed_cfg.source_url
        )
        fe.link(href=str(link))

        published = _entry_datetime(entry)
        if published:
            fe.pubDate(published)

        fe.title(t_title or item_title)

        combined = ""
        if t_desc:
            rendered_desc = _render_text_with_pre(
                t_desc, headings=feed_cfg.full_content_extract_sections
            )
            label = html.escape(f"Translation ({feed_cfg.target_lang})")
            combined += f"<p><strong>{label}</strong></p>\n{rendered_desc}\n"
        if CFG.original_mode == "text" and item_desc:
            combined += f"\n<hr/>\n<p><strong>Original</strong></p>\n{item_desc}\n"
        elif CFG.original_mode == "link" and link:
            combined += (
                f"\n<hr/>\n<p><strong>Original</strong></p>\n"
                f'<p><a href="{link}">{link}</a></p>\n'
            )
        fe.description(combined or t_desc or "")

    return fg.rss_str(pretty=True)


_EXCERPT_STRIP_RE = re.compile(
    r"\[\[\[/?PRE\]\]\]|\[\[\[IMGURL:.*?\]\]\]|\[\[\[IMG:.*?\]\]\]"
)

_HTML_PAGE_STYLE = (
    "<style>"
    "body{max-width:800px;margin:2rem auto;padding:0 1rem;"
    "font-family:system-ui,sans-serif;line-height:1.5;color:#222;}"
    "article{margin-bottom:2.5rem;padding-bottom:2rem;border-bottom:1px solid #ddd;}"
    "h1{font-size:1.4rem;} h1 a{color:inherit;}"
    "h2{font-size:1.15rem;margin-bottom:.25rem;}"
    "h2 a{color:inherit;text-decoration:none;} h2 a:hover{text-decoration:underline;}"
    "pre{white-space:pre-wrap;background:#f5f5f5;padding:.5rem;overflow-x:auto;}"
    "img{max-width:100%;height:auto;}"
    ".original{color:#555;}"
    ".excerpt{color:#444;}"
    ".links{font-size:.85rem;}"
    ".label{font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;"
    "color:#888;margin:1rem 0 .25rem;}"
    "</style>"
)


def _plain_excerpt(text: str, max_chars: int = 220) -> str:
    if not text:
        return ""
    stripped = _EXCERPT_STRIP_RE.sub(" ", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return clamp(stripped, max_chars)


def _html_document(title: str, body_parts: list[str], lang: str) -> str:
    parts: list[str] = [
        "<!doctype html>",
        f'<html lang="{html.escape(lang.lower())}">',
        "<head>",
        '<meta charset="utf-8"/>',
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>',
        f"<title>{html.escape(title)}</title>",
        _HTML_PAGE_STYLE,
        "</head>",
        "<body>",
        *body_parts,
        "</body></html>",
    ]
    return "\n".join(parts)


def build_feed_index_html(
    feed_cfg: FeedConfig,
    entries: list[Any],
    translated_title: dict[int, str],
    translated_desc: dict[int, str],
    original_title: dict[int, str],
    original_link: dict[int, str],
    entry_slugs: dict[int, str],
) -> str:
    """Render the feed's translated entries as a browsable list page.

    Each entry's title still links to the original article; a separate link
    points at that entry's own locally cached page (/feeds/{id}/{slug}).
    """
    body: list[str] = [
        f"<h1>{html.escape(feed_cfg.name)}</h1>",
        (
            f'<p><a href="{html.escape(feed_cfg.source_url)}">source</a>'
            f' &middot; <a href="/feeds/{html.escape(feed_cfg.id)}.xml">RSS</a></p>'
        ),
    ]

    shown = 0
    for idx, entry in enumerate(entries):
        t_title = translated_title.get(idx, "")
        t_desc = translated_desc.get(idx, "")
        slug = entry_slugs.get(idx, "")
        if (not t_title and not t_desc) or not slug:
            continue
        shown += 1

        item_title = original_title.get(idx, "")
        link = (
            original_link.get(idx, "")
            or getattr(entry, "link", None)
            or entry.get("link")
            or feed_cfg.source_url
        )
        excerpt = _plain_excerpt(t_desc)

        body.append("<article>")
        body.append(
            f'<h2><a href="{html.escape(str(link))}">'
            f"{html.escape(t_title or item_title)}</a></h2>"
        )
        if excerpt:
            body.append(f'<p class="excerpt">{html.escape(excerpt)}</p>')
        body.append(
            '<p class="links">'
            f'<a href="/feeds/{html.escape(feed_cfg.id)}/{slug}">'
            "Translated entry &rarr;</a></p>"
        )
        body.append("</article>")

    if shown == 0:
        body.append("<p>No translated entries yet.</p>")

    return _html_document(feed_cfg.name, body, feed_cfg.target_lang)


def build_entry_detail_html(
    feed_cfg: FeedConfig,
    t_title: str,
    t_desc: str,
    item_title: str,
    original_desc_html: str,
    link: str,
) -> str:
    """Render a single translated entry as its own page.

    original_desc_html must already be safely escaped/rendered HTML -- this
    function does not sanitize it.
    """
    title = t_title or item_title
    body: list[str] = [
        f'<p><a href="/feeds/{html.escape(feed_cfg.id)}">&larr; {html.escape(feed_cfg.name)}</a></p>',
        "<article>",
        f'<h1><a href="{html.escape(str(link))}">{html.escape(title)}</a></h1>',
    ]
    if t_desc:
        body.append(
            _render_text_with_pre(
                t_desc, headings=feed_cfg.full_content_extract_sections
            )
        )

    if CFG.original_mode == "text" and original_desc_html:
        body.append('<p class="label">Original</p>')
        body.append(f'<div class="original">{original_desc_html}</div>')
    elif CFG.original_mode == "link" and link:
        escaped_link = html.escape(str(link))
        body.append(
            f'<p class="label">Original</p>'
            f'<p><a href="{escaped_link}">{escaped_link}</a></p>'
        )
    body.append("</article>")

    return _html_document(title or feed_cfg.name, body, feed_cfg.target_lang)


CSP_HEADER = "default-src 'none'; img-src * data:; style-src 'unsafe-inline'"

app = FastAPI(title="RSS Translate Proxy", version="1.0.0")


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print(f"[{ts}] {msg}", flush=True)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    dur_ms = int((time.time() - start) * 1000)
    _log(
        f"req method={request.method} path={request.url.path} status={response.status_code} ms={dur_ms}"
    )
    return response


@app.get("/")
def root():
    return {
        "service": "rss-translate-proxy",
        "feeds": [f"/feeds/{f.id}.xml" for f in CFG.feeds],
        "feeds_html": [f"/feeds/{f.id}" for f in CFG.feeds],
        "health": "/healthz",
        "status": "/status",
    }


@app.get("/healthz")
def healthz():
    return {"ok": True}


def _iso_time(ts: int | None) -> str | None:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat() if ts else None


@app.get("/status")
def status():
    """What the worker last recorded per feed. /healthz stays a liveness check,
    so a broken source doesn't mark the web container unhealthy."""
    feeds = []
    for f in CFG.feeds:
        row = feed_status_get(CFG.sqlite_path, f.id)
        if not row:
            state = "pending"
        else:
            state = "error" if row["error"] else "ok"
        feeds.append(
            {
                "id": f.id,
                "name": f.name,
                "state": state,
                "last_checked": _iso_time(row.get("checked_at")),
                "last_success": _iso_time(row.get("success_at")),
                "items": row.get("item_count"),
                "error": row.get("error"),
            }
        )
    return {"poll_seconds": CFG.poll_seconds, "feeds": feeds}


@app.get("/images/{name}")
def image(name: str):
    if not re.fullmatch(r"[A-Fa-f0-9]{64}\.[A-Za-z0-9]+", name):
        raise HTTPException(status_code=404, detail="Not found")
    path = os.path.abspath(os.path.join(CFG.image_dir, name))
    if not path.startswith(os.path.abspath(CFG.image_dir) + os.sep):
        raise HTTPException(status_code=404, detail="Not found")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Not found")
    mime, _ = mimetypes.guess_type(path)
    _log(f"image serve name={name} bytes={os.path.getsize(path)}")
    return FileResponse(path, media_type=mime or "application/octet-stream")


@app.get("/feeds/{feed_id}.xml")
async def translated_feed(feed_id: str):
    feed_cfg = next((f for f in CFG.feeds if f.id == feed_id), None)
    if not feed_cfg:
        raise HTTPException(status_code=404, detail="Unknown feed_id")

    xml = feed_cache_get(CFG.sqlite_path, feed_id)
    if xml is None:
        _log(f"feed_cache miss feed_id={feed_id}")
        xml_bytes = build_translated_feed_xml(feed_cfg, [], {}, {}, {}, {}, {})
    else:
        _log(f"feed_cache hit feed_id={feed_id} bytes={len(xml)}")
        xml_bytes = xml.encode("utf-8")
    return Response(content=xml_bytes, media_type="application/rss+xml; charset=utf-8")


@app.get("/feeds/{feed_id}")
async def translated_feed_html(feed_id: str):
    feed_cfg = next((f for f in CFG.feeds if f.id == feed_id), None)
    if not feed_cfg:
        raise HTTPException(status_code=404, detail="Unknown feed_id")

    html_content = feed_cache_get_html(CFG.sqlite_path, feed_id)
    if html_content is None:
        _log(f"feed_cache_html miss feed_id={feed_id}")
        html_content = build_feed_index_html(feed_cfg, [], {}, {}, {}, {}, {})
    else:
        _log(f"feed_cache_html hit feed_id={feed_id} bytes={len(html_content)}")
    return Response(
        content=html_content,
        media_type="text/html; charset=utf-8",
        headers={"Content-Security-Policy": CSP_HEADER},
    )


@app.get("/feeds/{feed_id}/{slug}")
async def translated_entry_html(feed_id: str, slug: str):
    feed_cfg = next((f for f in CFG.feeds if f.id == feed_id), None)
    if not feed_cfg:
        raise HTTPException(status_code=404, detail="Unknown feed_id")
    if not ENTRY_SLUG_RE.fullmatch(slug):
        raise HTTPException(status_code=404, detail="Unknown entry")

    html_content = entry_cache_get_html(CFG.sqlite_path, feed_id, slug)
    if html_content is None:
        raise HTTPException(status_code=404, detail="Unknown entry")
    _log(f"entry_cache_html hit feed_id={feed_id} slug={slug}")
    return Response(
        content=html_content,
        media_type="text/html; charset=utf-8",
        headers={"Content-Security-Policy": CSP_HEADER},
    )
