import re
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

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
    """Marks every line, as the title and description are sent together."""
    return "\n".join(f"T:{line}" for line in text.split("\n")), "libretranslate"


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
            if calls == 1:
                raise RuntimeError("timed out")
            return fake_translate(text)

        self.patch("worker.translate_text", side_effect=flaky)
        self.assertEqual(worker.translate_feed(self.feed), 2)
        self.assertEqual(self.titles(), ["T:New", "T:Old"])

    def test_one_bad_item_does_not_block_the_others(self):
        self.source(rss(("One", "1"), ("Bad", "2"), ("Three", "3")))

        def picky(text, *_args):
            if text.startswith("Bad"):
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


class HtmlSummaryTests(WorkerTestCase):
    def setUp(self):
        super().setUp()
        self.translate = self.patch(
            "worker.translate_text", side_effect=lambda t, *_: (t, "x")
        )

    def output(self):
        """The item's description in the feed, and its own page."""
        xml = app.feed_cache_get(app.CFG.sqlite_path, "a")
        entry_id = REAL_PARSE(xml.encode()).entries[0].id
        page = app.entry_cache_get_html(
            app.CFG.sqlite_path, "a", app.entry_slug(entry_id)
        )
        # Not feedparser: it would sanitize the description.
        return ElementTree.fromstring(xml).findtext("channel/item/description"), page

    def test_html_summary_is_translated_as_text(self):
        self.source(rss(("One", "<![CDATA[<p>Hi <b>you</b></p><p>two</p>]]>")))
        worker.translate_feed(self.feed)
        sent = self.translate.call_args.args[0]
        self.assertNotIn("<", sent)
        feed_html, page = self.output()
        self.assertIn("<p>\nHi you<br/>two\n</p>", feed_html)
        self.assertIn("<p>Hi <b>you</b></p>", feed_html)  # the original
        self.assertNotIn("&lt;", feed_html + page)

    def test_full_text_original_is_rendered(self):
        self.source(rss(("One", "s")))
        text = "a <b> c\n\n[[[IMG:http://x/i.png]]]\n\nd"
        self.patch("worker.fetch_full_text", return_value=text)
        worker.translate_feed(replace(self.feed, fetch_full_content=True))
        for output in self.output():
            self.assertEqual(output.count("a &lt;b&gt; c"), 2)
            self.assertEqual(output.count('<img src="http://x/i.png"/>'), 2)
            self.assertNotIn("[[[", output)


class RefreshTests(WorkerTestCase):
    def setUp(self):
        super().setUp()
        self.patch("worker.translate_text", side_effect=fake_translate)
        self.seen: list[tuple] = []
        self.next_status = 200

        def parse(_url, etag=None, modified=None):
            self.seen.append((etag, modified))
            data = b"" if self.next_status == 304 else rss(("One", "1"))
            parsed = REAL_PARSE(data)
            parsed["status"] = self.next_status
            parsed["etag"] = '"v1"'
            return parsed

        self.patch("worker.feedparser.parse", side_effect=parse)

    def test_unchanged_feed_is_skipped_and_keeps_its_items(self):
        worker.translate_feed(self.feed)
        self.next_status = 304
        self.assertEqual(worker.translate_feed(self.feed), 0)
        self.assertEqual(self.seen, [(None, None), ('"v1"', None)])
        self.assertEqual(self.titles(), ["T:One"])
        self.assertEqual(app.status()["feeds"][0]["state"], "ok")

    def test_full_run_after_config_change_or_refresh_time(self):
        worker.translate_feed(self.feed)
        with mock.patch("worker.CFG.render_version", "other"):
            worker.translate_feed(self.feed)
        with mock.patch("worker.CFG.refresh_seconds", 0):
            worker.translate_feed(self.feed)
        self.assertEqual(self.seen, [(None, None)] * 3)

    def test_failed_items_are_retried_next_run(self):
        with mock.patch("worker.translate_text", side_effect=RuntimeError("no")):
            worker.translate_feed(self.feed)
        status = app.status()["feeds"][0]
        self.assertEqual((status["state"], status["items"]), ("error", 0))
        worker.translate_feed(self.feed)
        self.assertEqual(self.seen, [(None, None)] * 2)
        self.assertEqual(self.titles(), ["T:One"])

    def test_http_error_keeps_the_served_feed(self):
        worker.translate_feed(self.feed)
        self.next_status = 503
        worker.run_once()
        self.assertEqual(self.titles(), ["T:One"])
        status = app.status()["feeds"][0]
        self.assertEqual(status["state"], "error")
        self.assertIn("503", status["error"])
        self.assertIsNotNone(status["last_success"])

    def test_full_text_is_cached_and_outlives_a_failed_refresh(self):
        feed = replace(self.feed, fetch_full_content=True)
        fetch = self.patch("worker.fetch_full_text", return_value="article")
        worker.translate_feed(feed)
        worker.translate_feed(feed)
        self.assertEqual(fetch.call_count, 1)
        fetch.side_effect = RuntimeError("HTTP 500")
        with mock.patch("worker.CFG.refresh_seconds", 0):
            self.assertEqual(worker.translate_feed(feed), 0)
        self.assertEqual(fetch.call_count, 2)
        self.assertIn("T:article", app.feed_cache_get(app.CFG.sqlite_path, "a"))

    def test_feed_language_is_used(self):
        feed = replace(self.feed, source_lang="uk", target_lang="SV")
        translate = self.patch("worker.translate_text", side_effect=fake_translate)
        worker.translate_feed(feed)
        translate.assert_called_with("One", "uk", "SV")
        xml = app.feed_cache_get(app.CFG.sqlite_path, "a")
        self.assertIn("Translation (SV)", xml)
        self.assertIn("<language>sv</language>", xml)


class ProviderTests(WorkerTestCase):
    def test_deepl_falls_back_without_key_and_on_quota(self):
        self.patch("worker._lt_ready", return_value=True)
        self.patch("worker.libretranslate_sync", return_value=["lt"])
        self.patch("worker.CFG.translation_provider", "deepl")
        self.assertEqual(
            worker.translate_text("x", "auto", "EN"), ("lt", "libretranslate")
        )
        self.patch(
            "worker.deepl_translate_sync", side_effect=worker._DeepLQuotaExceeded()
        )
        self.assertEqual(
            worker.translate_text("x", "auto", "EN"), ("lt", "libretranslate")
        )


class TextTests(WorkerTestCase):
    def test_scripts_and_styles_are_removed(self):
        text = worker.html_to_text(
            "<p>a</p><SCRIPT type='x'>evil()</SCRIPT ><style>.b{}</style><p>c</p>"
        )
        self.assertEqual(re.sub(r"\s+", " ", text), "a c")

    def test_inline_tags_and_cells_keep_words_apart(self):
        text = worker.html_to_text(
            '<p>See <a href="x">http://evil.example/a</a> and <b>bo</b>ld </p>'
            "<table><tr><td>a.exe</td><td>1.2.3.4</td></tr></table>"
            "<pre>if x:\n    <span>y</span> <span>z</span></pre>"
        )
        self.assertEqual(
            text,
            "See http://evil.example/a and bold\na.exe 1.2.3.4\n"
            "[[[PRE]]]\nif x:\n    y z\n[[[/PRE]]]",
        )

    def test_entities_stay_text_in_html_only(self):
        def desc(summary):
            return app.entry_text({"title": "t", "summary": summary})[1]

        self.assertEqual(
            worker.html_to_text(desc("<p>use &lt;script&gt; &amp; x</p>")),
            "use <script> & x",
        )
        self.assertEqual(desc("a &amp; vector<int>"), "a & vector<int>")
        self.assertFalse(app.looks_like_html("vector<int> a < b > c <APT28>"))

    def test_long_text_is_chunked_and_detected_once(self):
        lines = [f"{i} {'ю' * 600}" for i in range(10)]
        sent = []

        def echo(texts, source, _target):
            self.assertEqual(source, "uk")
            sent.extend(texts)
            return [t.strip() for t in texts]

        self.patch("worker._lt_ready", return_value=True)
        detect = self.patch("worker._lt_detect", return_value="uk")
        self.patch("worker.libretranslate_sync", side_effect=echo)
        self.assertEqual(worker.translate_lines(lines, "auto", "EN")[0], lines)
        self.assertGreater(len(sent), 1)
        self.assertLessEqual(max(map(len, sent)), app.CFG.lt_chunk_chars)
        self.assertEqual(detect.call_count, 1)

    def test_byte_chunks_respect_the_limit(self):
        text = "\n".join(["ю" * 100] * 20)
        chunks = worker._chunk_text_bytes(text, 1000)
        self.assertEqual("\n".join(chunks), text)
        self.assertLessEqual(max(len(c.encode()) for c in chunks), 600)


class ProtectionTests(WorkerTestCase):
    LINES = (
        "Файл з http://evil.example/a та hXXps[:]//evil[.]com[:]8080/x, далі",
        "",
        "  [[[IMG:http://x/i.png]]] CVE-2026-12345 і admin@evil[.]example",
        "192.0.2.1 d41d8cd98f00b204e9800998ecf8427e",
        "[[[PRE]]]",
        "    msiexec.exe /i evil[.]top/a.msi Текст",
        "[[[/PRE]]]",
        "Кінець",
    )

    def run_with(self, engine):
        calls = self.patch(
            "worker.translate_text", side_effect=lambda t, *_: (engine(t), "x")
        )
        return worker.translate_lines(list(self.LINES), "uk", "EN")[0], calls

    def test_only_words_are_sent_and_all_else_is_kept(self):
        out, calls = self.run_with(lambda t: t)
        self.assertEqual(out, list(self.LINES))
        self.assertEqual(
            [c.args[0] for c in calls.call_args_list],
            ["Файл з X0X та X1X далі\nX0X X1X і X2X\nКінець"],
        )

    def test_changed_token_spelling_is_understood(self):
        out, calls = self.run_with(lambda t: t.replace("X0X", "х 0 X"))
        self.assertEqual(out, list(self.LINES))
        self.assertEqual(calls.call_count, 1)

    def test_nothing_is_lost_when_the_translator_drops_things(self):
        for name, engine in {
            "tokens": lambda t: re.sub(r"X\dX", "ZZ", t),
            "one token": lambda t: t.replace("X1X", ""),
            "doubled token": lambda t: t.replace("X0X", "X0X X0X"),
            "lines": lambda t: t.replace("\n", " "),
            "everything": lambda t: "",
        }.items():
            with self.subTest(name):
                self.assertEqual(self.run_with(engine)[0], list(self.LINES))

    def test_text_without_words_is_not_sent(self):
        translate = self.patch("worker.translate_text")
        lines = ["CVE-2026-12345", "1.2.3.4 - 5"]
        self.assertEqual(worker.translate_lines(lines, "uk", "EN"), (lines, "none"))
        translate.assert_not_called()

    def test_only_damaged_old_translations_are_redone(self):
        def usable(text, engine="deepl", revision=None):
            row = {
                "engine": engine,
                "revision": revision,
                "translated_title": "t",
                "translated_desc": text,
            }
            return worker.translation_usable(row, "т", "див. CVE-2026-12345")

        self.assertTrue(usable("see CVE-2026-12345"))
        self.assertFalse(usable("see ZZCVE-2026-12345ZZ"))
        self.assertFalse(usable("see"))
        self.assertFalse(usable("see CVE-2026-12345", engine="libretranslate"))
        self.assertTrue(usable("see", engine="libretranslate", revision=2))


class ConfigTests(unittest.TestCase):
    def test_feed_languages_default_to_the_global_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                "translation: {source_lang: uk, target_lang: en}\n"
                "feeds:\n"
                "  - {id: a, source_url: x}\n"
                "  - {id: b, source_url: x, source_lang: PL, target_lang: sv}\n",
                encoding="utf-8",
            )
            feeds = app.load_config(str(path)).feeds
        self.assertEqual(
            [(f.source_lang, f.target_lang) for f in feeds],
            [("uk", "EN"), ("pl", "SV")],
        )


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
