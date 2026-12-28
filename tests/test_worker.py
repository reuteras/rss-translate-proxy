import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import feedparser
import yaml

import app
import worker
from scripts.bump_render_version import bump_render_version

REAL_PARSE = feedparser.parse


def rss(*items: tuple[str, str]) -> bytes:
    """A feed with (title, description) items, newest first."""
    body = "".join(
        f"<item><title>{title}</title><guid>{n}</guid>"
        f"<link>http://source.invalid/{n}</link><description>{desc}</description>"
        f"<pubDate>Tue, {20 - n:02d} Oct 2026 10:00:00 GMT</pubDate></item>"
        for n, (title, desc) in enumerate(items)
    )
    return (
        '<rss version="2.0"><channel><title>x</title><link>http://x</link>'
        f"<description>d</description>{body}</channel></rss>"
    ).encode()


def fake_translate(text, *_args):
    return f"T:{text}", "libretranslate"


class WorkerTestCase(unittest.TestCase):
    def setUp(self):
        with sqlite3.connect(app.CFG.sqlite_path) as con:
            for (table,) in con.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall():
                con.execute(f"DELETE FROM {table}")
        self.feed = app.CFG.feeds[0]
        for target in ("time.sleep", "heartbeat", "log"):
            self.patch(f"worker.{target}")

    def patch(self, target, *args, **kwargs):
        patcher = mock.patch(target, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def source(self, data: bytes):
        return self.patch(
            "worker.feedparser.parse", side_effect=lambda *a, **k: REAL_PARSE(data)
        )

    def titles(self) -> list[str]:
        xml = app.feed_cache_get(app.CFG.sqlite_path, "a") or ""
        return [e.title for e in REAL_PARSE(xml.encode()).entries]


class TranslateFeedTests(WorkerTestCase):
    def test_retry_keeps_titles_with_their_items(self):
        self.source(rss(("New", "new body"), ("Old", "old body")))
        calls = 0

        def flaky(text, *_args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("timed out")
            return fake_translate(text)

        self.patch("worker.translate_text", side_effect=flaky)
        self.assertEqual(worker.translate_feed(self.feed), 2)
        self.assertEqual(self.titles(), ["T:New", "T:Old"])

    def test_one_bad_item_does_not_block_the_others(self):
        self.source(rss(("One", "1"), ("Bad", "2"), ("Three", "3")))

        def picky(text, *_args):
            if text == "Bad":
                raise RuntimeError("error 400")
            return fake_translate(text)

        self.patch("worker.translate_text", side_effect=picky)
        self.assertEqual(worker.translate_feed(self.feed), 2)
        self.assertEqual(self.titles(), ["T:One", "T:Three"])

    def test_unavailable_provider_stops_the_feed(self):
        self.source(rss(("One", "1"), ("Two", "2")))
        translate = self.patch(
            "worker.translate_text", side_effect=worker._ProviderUnavailable("down")
        )
        self.assertEqual(worker.translate_feed(self.feed), 0)
        self.assertEqual(translate.call_count, 5)

    def test_dates_and_engine_are_kept(self):
        self.source(rss(("One", "1")))
        self.patch("worker.translate_text", side_effect=fake_translate)
        worker.translate_feed(self.feed)
        xml = app.feed_cache_get(app.CFG.sqlite_path, "a")
        self.assertIn("<pubDate>Tue, 20 Oct 2026 10:00:00 +0000</pubDate>", xml)
        with sqlite3.connect(app.CFG.sqlite_path) as con:
            engines = con.execute("SELECT engine FROM translations").fetchall()
        self.assertEqual(engines, [("libretranslate",)])

    def test_run_once_continues_after_a_crashing_feed(self):
        translate = self.patch("worker.translate_feed", side_effect=[ValueError(), 1])
        worker.run_once()
        self.assertEqual(translate.call_count, 2)


class ProviderTests(WorkerTestCase):
    def test_deepl_falls_back_without_key_and_on_quota(self):
        self.patch("worker._lt_ready", return_value=True)
        self.patch("worker.libretranslate_sync", return_value=["lt"])
        self.patch("worker.CFG.translation_provider", "deepl")
        self.assertEqual(worker.translate_text("x", "EN"), ("lt", "libretranslate"))
        self.patch(
            "worker.deepl_translate_sync", side_effect=worker._DeepLQuotaExceeded()
        )
        self.assertEqual(worker.translate_text("x", "EN"), ("lt", "libretranslate"))


class TextTests(WorkerTestCase):
    def test_scripts_and_styles_are_removed(self):
        text = worker.html_to_text(
            "<p>a</p><SCRIPT type='x'>evil()</SCRIPT ><style>.b{}</style><p>c</p>"
        )
        self.assertEqual(re.sub(r"\s+", " ", text), "a c")

    def test_long_text_is_chunked_and_round_trips(self):
        para = "[[[IMG:http://x/i.png]]]\nSee http://evil.example/a CVE-2026-12345\n"
        text = "\n\n".join(f"{i} {'ю' * 600}\n{para}".strip() for i in range(10))
        sent = []

        def echo(texts, *_args):
            sent.extend(texts)
            # Translators tend to trim surrounding whitespace.
            return [t.strip() for t in texts]

        self.patch("worker._lt_ready", return_value=True)
        self.patch("worker.libretranslate_sync", side_effect=echo)
        self.assertEqual(worker._translate_protected(text, "EN")[0], text)
        self.assertGreater(len(sent), 1)
        self.assertLessEqual(max(map(len, sent)), app.CFG.lt_chunk_chars)

    def test_byte_chunks_respect_the_limit(self):
        text = "\n".join(["ю" * 100] * 20)
        chunks = worker._chunk_text_bytes(text, 1000)
        self.assertEqual("\n".join(chunks), text)
        self.assertLessEqual(max(len(c.encode()) for c in chunks), 600)


class BumpRenderVersionTests(unittest.TestCase):
    def test_bump(self):
        for line in ('  render_version: "v1"\n', "  render_version: v1  # note\n", ""):
            with self.subTest(line=line), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.yaml"
                path.write_text(f"cache:\n{line}  ttl_seconds: 5\n", encoding="utf-8")
                bump_render_version(path)
                data = path.read_text(encoding="utf-8")
                self.assertEqual(
                    yaml.safe_load(data)["cache"],
                    {"render_version": "v2", "ttl_seconds": 5},
                )
                self.assertEqual(data.count("render_version"), 1)
                self.assertEqual("# note" in data, "# note" in line)


if __name__ == "__main__":
    unittest.main()
