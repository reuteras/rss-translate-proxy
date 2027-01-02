"""Tests for the web pages, the feed output and the database."""

import asyncio
import sqlite3
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

import httpx2

import app
from tests.test_worker import WorkerTestCase

NAME = "0" * 64


def get(path: str) -> httpx2.Response:
    """Request a page from the app, without a server."""

    async def request() -> httpx2.Response:
        transport = httpx2.ASGITransport(app=app.app)
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get(path)

    with mock.patch("app._log"):
        return asyncio.run(request())


class VersionTests(unittest.TestCase):
    def test_app_version_matches_pyproject(self):
        # Not at the top: the older ruff in super-linter takes tomllib for a
        # third-party module and wants another import order than ours.
        import tomllib

        pyproject = Path(__file__).parent.parent / "pyproject.toml"
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        self.assertEqual(app.app.version, project["version"])


class PageTests(WorkerTestCase):
    def test_overview(self):
        self.assertEqual(get("/healthz").json(), {"ok": True})
        overview = get("/").json()
        self.assertEqual(overview["feeds"], ["/feeds/a.xml", "/feeds/b.xml"])
        self.assertEqual(overview["feeds_html"], ["/feeds/a", "/feeds/b"])

    def test_feed_before_the_first_run(self):
        response = get("/feeds/a.xml")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            ElementTree.fromstring(response.text).findtext("channel/title"), "Feed A"
        )
        page = get("/feeds/a")
        self.assertIn("No translated entries yet", page.text)

    def test_stored_pages(self):
        path = app.CFG.sqlite_path
        slug = app.entry_slug("1")
        app.feed_cache_put(path, "a", "<rss/>", "<p>index</p>")
        app.entry_cache_put(path, "a", slug, "<p>entry</p>")
        feed = get("/feeds/a.xml")
        self.assertEqual(feed.text, "<rss/>")
        self.assertIn("application/rss+xml", feed.headers["content-type"])
        for url, text in (("a", "<p>index</p>"), (f"a/{slug}", "<p>entry</p>")):
            with self.subTest(url):
                page = get(f"/feeds/{url}")
                self.assertEqual(page.text, text)
                self.assertIn("text/html", page.headers["content-type"])
                self.assertIn(
                    "default-src 'none'", page.headers["content-security-policy"]
                )

    def test_unknown_pages(self):
        slug = app.entry_slug("1")
        app.entry_cache_put(app.CFG.sqlite_path, "a", slug, "x")
        app.entry_cache_put(app.CFG.sqlite_path, "a", "odd", "x")
        for url in ("c.xml", "c", f"c/{slug}", f"b/{slug}", "a/odd", f"a/{'0' * 16}"):
            with self.subTest(url):
                self.assertEqual(get(f"/feeds/{url}").status_code, 404)

    def test_status(self):
        path = app.CFG.sqlite_path

        def states():
            return [f["state"] for f in get("/status").json()["feeds"]]

        self.assertEqual(states(), ["pending", "pending"])
        app.feed_status_update(path, "a", checked_at=0, success_at=60, item_count=3)
        app.feed_status_update(path, "b", checked_at=120, error="HTTP 500")
        self.assertEqual(states(), ["ok", "error"])
        first, second = get("/status").json()["feeds"]
        self.assertEqual(first["last_success"], "1970-01-01T00:01:00+00:00")
        self.assertEqual((first["items"], first["error"]), (3, None))
        self.assertEqual(second["error"], "HTTP 500")
        self.assertIsNone(second["last_success"])


class ImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.images = Path(tmp.name) / "images"
        self.images.mkdir()
        patcher = mock.patch.object(app.CFG, "image_dir", str(self.images))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_stored_image(self):
        for extension, mime in (("png", "image/png"), ("bin", "application/octet-")):
            with self.subTest(extension):
                (self.images / f"{NAME}.{extension}").write_bytes(b"image")
                response = get(f"/images/{NAME}.{extension}")
                self.assertEqual(response.content, b"image")
                self.assertTrue(response.headers["content-type"].startswith(mime))

    def test_other_files_are_not_served(self):
        (self.images.parent / f"{NAME}.png").write_bytes(b"secret")
        (self.images / "notes.txt").write_bytes(b"secret")
        for name in (f"{NAME}.png", "notes.txt", f"..%2F{NAME}.png", f"{NAME}.p%2Fg"):
            with self.subTest(name):
                self.assertEqual(get(f"/images/{name}").status_code, 404)

    def test_svg_cannot_run_scripts(self):
        (self.images / f"{NAME}.svg").write_text("<svg/>", encoding="utf-8")
        policy = get(f"/images/{NAME}.svg").headers.get("content-security-policy", "")
        self.assertIn("default-src 'none'", policy)


class OutputTests(unittest.TestCase):
    LINK = 'https://s.example/?a=1&b="><i>x</i>'

    def description(self, mode: str, link: str = LINK) -> str:
        with mock.patch.object(app.CFG, "original_mode", mode):
            xml = app.build_translated_feed_xml(
                app.CFG.feeds[0],
                [{"id": "1"}],
                {0: "Title"},
                {0: "Text"},
                {0: "Source title"},
                {0: "<p>Source text</p>"},
                {0: link},
            )
        return ElementTree.fromstring(xml).findtext("channel/item/description") or ""

    def test_original_in_the_feed(self):
        self.assertIn("<p>Source text</p>", self.description("text"))
        self.assertIn('<a href="http://x/">', self.description("link", "http://x/"))
        for mode in ("text", "none"):
            self.assertNotIn("s.example", self.description(mode))
        self.assertNotIn("Original", self.description("none"))

    def test_links_are_escaped(self):
        description = self.description("link")
        self.assertNotIn("<i>", description)
        self.assertEqual(description.count("&amp;b=&quot;&gt;&lt;i&gt;x"), 2)

    def test_original_on_the_entry_page(self):
        def page(mode):
            with mock.patch.object(app.CFG, "original_mode", mode):
                return app.build_entry_detail_html(
                    app.CFG.feeds[0], "", "<b>", "Title <i>", "<p>Source</p>", self.LINK
                )

        self.assertIn('<div class="original"><p>Source</p></div>', page("text"))
        self.assertEqual(page("link").count("&quot;&gt;&lt;i&gt;x"), 3)
        for mode in ("text", "link", "none"):
            self.assertNotIn("<i>", page(mode))
            self.assertNotIn("<b>", page(mode))
        self.assertNotIn("Original", page("none"))
        self.assertIn(">Title &lt;i&gt;</a></h1>", page("none"))

    def test_text_is_rendered(self):
        def render(text, base_url=""):
            with mock.patch.object(app.CFG, "base_url", base_url):
                html = app._render_text_with_pre(text, headings=["Part <1>"])
            return html.replace("\n", "")

        for text, expected in (
            ("a\nb\n\n<c>", "<p>a<br/>b</p><p>&lt;c&gt;</p>"),
            ("Part <1>\n\nNote:", "<h3>Part &lt;1&gt;</h3><p><strong>Note:</strong></p>"),
            ("a[[[PRE]]]<b>[[[/PRE]]]c", "<p>a</p><pre>&lt;b&gt;</pre><p>c</p>"),
            ("a[[[PRE]]]b", "<p>a</p><p>b</p>"),
            ("[[[IMG:http://x/?a&b]]]a", '<img src="http://x/?a&amp;b"/><p>a</p>'),
            ("[[[IMGURL:1.png]]]", '<img src="/images/1.png"/>'),
        ):
            with self.subTest(text):
                self.assertEqual(render(text), expected)
        image = render("[[[IMGURL:1.png]]]", base_url="https://x")
        self.assertEqual(image, '<img src="https://x/images/1.png"/>')

    def test_entry_fields(self):
        content = {"title": " a &amp; b ", "content": [{"value": "text"}]}
        self.assertEqual(app.entry_text(content), ("a & b", "text"))
        self.assertEqual(app.entry_text({"content": [None]}), ("", ""))
        self.assertEqual(app.entry_text({"description": "d"}), ("", "d"))
        self.assertEqual(app.pick_item_id({"link": "l", "title": "t"}), "l")
        self.assertEqual(app.pick_item_id({"title": "t", "published": "p"}), "t|p")
        updated = app._entry_datetime({"updated_parsed": time.gmtime(60)})
        self.assertEqual(str(updated), "1970-01-01 00:01:00+00:00")
        self.assertIsNone(
            app._entry_datetime({"published_parsed": (10**9, 1, 1, 0, 0, 0)})
        )

    def test_long_text_is_cut(self):
        self.assertEqual(app.clamp(" abcd ", 4), "abcd")
        self.assertEqual(app.clamp("abcde", 4), "abc…")


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = f"{tmp.name}/new/cache.sqlite3"

    def test_old_database_gets_the_new_columns(self):
        Path(self.path).parent.mkdir()
        with sqlite3.connect(self.path) as con:
            con.execute(
                "CREATE TABLE translations (cache_key TEXT PRIMARY KEY, created_at"
                " INTEGER, engine TEXT, target_lang TEXT, src_hash TEXT,"
                " translated_title TEXT, translated_desc TEXT)"
            )
            con.execute("INSERT INTO translations (cache_key) VALUES ('old')")
            con.execute(
                "CREATE TABLE feed_cache (feed_id TEXT PRIMARY KEY, updated_at"
                " INTEGER, xml TEXT)"
            )
        for _ in range(2):
            app.ensure_db(self.path)
        self.assertIsNone(app.cache_get(self.path, "old")["revision"])
        app.cache_put(self.path, "new", "deepl", "EN", "h", "t", "d")
        self.assertEqual(app.cache_get(self.path, "new")["revision"], 2)
        app.feed_cache_put(self.path, "a", "<rss/>", "<p/>")
        self.assertEqual(app.feed_cache_get_html(self.path, "a"), "<p/>")

    def test_only_old_rows_are_purged(self):
        app.ensure_db(self.path)
        now = time.time()
        for age, name in ((100, "old"), (10, "new")):
            with mock.patch("app.time.time", return_value=now - age):
                app.cache_put(self.path, name, "deepl", "EN", "h", "t", "d")
                app.entry_cache_put(self.path, "a", name, "x")
                app.full_text_cache_put(self.path, name, "x")
        app.cache_purge_old(self.path, 50)
        for get_row in (
            lambda name: app.cache_get(self.path, name),
            lambda name: app.entry_cache_get_html(self.path, "a", name),
            lambda name: app.full_text_cache_get(self.path, name),
        ):
            self.assertIsNone(get_row("old"))
            self.assertIsNotNone(get_row("new"))

    def test_pages_are_kept_apart_by_render_version(self):
        app.ensure_db(self.path)
        app.feed_cache_put(self.path, "a", "<rss/>", "")
        self.assertEqual(app.feed_cache_get(self.path, "a"), "<rss/>")
        self.assertIsNone(app.feed_cache_get_html(self.path, "a"))
        with mock.patch.object(app, "CFG", replace(app.CFG, render_version="v2")):
            self.assertIsNone(app.feed_cache_get(self.path, "a"))


if __name__ == "__main__":
    unittest.main()
