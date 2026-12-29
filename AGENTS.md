# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project shape

This is a small, two-process Python service — not a framework project.
Everything lives in two files at the repo root:

- `app.py` — FastAPI web app. Defines config loading (`AppConfig`,
  `FeedConfig`, `load_config`), the SQLite cache helpers, IOC/marker
  protection used around translation, RSS rendering (`build_translated_feed_xml`),
  and the HTTP routes. It never talks to a translation API directly.
- `worker.py` — polling loop that does the actual work: fetch source feeds,
  optionally pull full article content, call the translation provider, write
  to the SQLite cache, and render feed XML. Imports shared helpers from `app.py`.

Keep this split: `app.py` only serves what's cached; `worker.py` is the only
place that fetches/translates.

## Dependencies

Follow the "less is safer" posture in the user's global CLAUDE.md:

- Don't add a new dependency for something that's a few lines of stdlib code.
- Current deps are deliberately few: `fastapi`, `uvicorn`, `PyYAML`, `httpx2`,
  `feedparser`, `feedgen`. Any addition should be justified.
- Pin exact versions; `uv.lock` is the source of truth for reproducible
  builds — regenerate it with `just lock` / `just lock-update`, never hand-edit.
- No postinstall/lifecycle scripts in added packages.

## Config changes

- `config.yaml` (per-deployment, gitignored) is the runtime source of truth;
  `config.yaml.example` must be kept in sync with any new fields added to
  `FeedConfig` or `AppConfig` in `app.py`, with comments explaining defaults.
- Same for `.env` / `.env.example` for secrets and endpoints.
- If a change alters how feed XML is rendered (not just translation logic),
  bump `cache.render_version` (or remind the user to run
  `just bump-render-version`) — the feed cache is keyed on it, so stale XML
  won't otherwise be rebuilt. The worker skips unchanged feeds (HTTP 304), so
  a new setting that affects rendering must also go into `_feed_fingerprint`
  in `worker.py` (fields of `FeedConfig` are included automatically), and a
  code change to text extraction or rendering must raise `CONTENT_REVISION`.

## Translation-sensitive code

- `translate_lines` in `worker.py` keeps translators from mangling content. It
  sends plain lines (no markers for line breaks), leaves lines without words and
  `[[[PRE]]]` blocks alone, and swaps IOCs and image markers for `X0X` tokens
  (`split_protected`/`restore_tokens` in `app.py`). It must check what comes
  back (number of lines, each token exactly once) and otherwise translate around
  the protected parts. Real engines do break this: LibreTranslate garbled the
  earlier `ZZZMARKER0ZZZ` tokens and dropped the IOCs in them. Try changes here
  against a real LibreTranslate, in both directions, not only with the stubs.
- `worker.py` chunks text before sending to translation providers
  (`_chunk_text` for LibreTranslate, `_chunk_text_bytes` for DeepL's 128KiB
  request limit). They split at line breaks. Preserve chunk-then-rejoin behavior if you change
  provider calls.
- DeepL quota exhaustion (`_DeepLQuotaExceeded`) triggers an automatic
  fallback to LibreTranslate in `translate_text` — don't remove this without
  discussing it, it's a deliberate resilience feature.

## Testing changes

Run `just test` (stdlib `unittest`, in `tests/`; no network or `config.yaml`
needed) and add a test for each bug fixed. For changes to fetching or provider
calls, also run the app and worker locally or via `docker compose up`, and
check `/feeds/<id>.xml`, `/status` and the worker logs. Run `ruff check .` before considering Python changes done.

## LibreTranslate image

- `libretranslate/Dockerfile` is upstream's image plus `apt-get upgrade` and
  newer Python packages over upstream's exact pins (Flask 3, Werkzeug 3,
  Flask-Babel 4, waitress 3, requests), from `libretranslate/requirements.txt`
  (hashes; compiled from `requirements.in`, command in its header). Upstream
  v1.10.0 and its main branch still pin Flask 2.2.5/Werkzeug 2.3.8.
- `pip check` runs in the build and only libretranslate's own pins may
  conflict. That doesn't prove the app works: Flask-Babel 3.1.0 passed it and
  still crashed on Flask 3. After any change, build, run it with
  `LT_LOAD_ONLY=en,uk` and send a `/translate` with the worker's payload
  (`q` as a list, `source: auto`, `format: text`). Drop overrides that a new
  upstream release already ships.

## Security notes

- `/images/{name}` validates the filename against a strict
  `[A-Fa-f0-9]{64}\.[A-Za-z0-9]+` pattern and resolves the path within
  `CFG.image_dir` before serving — preserve this if touching that route,
  it's the only user-controlled path in the app.
- Feed content is fetched from external, sometimes untrusted sources. Don't
  add functionality that executes or evaluates fetched content — treat it as
  data only (text/HTML extraction, never `eval`/template execution).
