"""Tests for the worker's requests: full text, translation services, images."""

import base64
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import httpx2

import app
import worker
from tests.test_worker import WorkerTestCase

REAL_CLIENT = httpx2.Client


class HttpTestCase(WorkerTestCase):
    """Answers requests from self.answers, {path: response or exception}."""

    def setUp(self):
        super().setUp()
        self.answers = {}
        self.requests = []

        def answer(request):
            self.requests.append(request)
            response = self.answers[request.url.path]
            if isinstance(response, Exception):
                raise response
            return response

        self.patch(
            "worker.httpx2.Client",
            lambda **kwargs: REAL_CLIENT(
                transport=httpx2.MockTransport(answer), **kwargs
            ),
        )

    def sent(self) -> dict:
        return json.loads(self.requests[-1].content)


class FullTextTests(HttpTestCase):
    URL = "https://site.example/article"

    def test_page_is_fetched_as_text(self):
        self.answers["/article"] = httpx2.Response(200, text="<p>One</p><p>Two</p>")
        self.assertEqual(worker.fetch_full_text(self.URL), "One\nTwo")
        self.assertIn("rss-translate-proxy", self.requests[0].headers["user-agent"])
        self.assertEqual(worker.fetch_full_text(""), "")

    def test_http_errors(self):
        self.answers["/article"] = httpx2.Response(404)
        with self.assertRaisesRegex(RuntimeError, "HTTP 404"):
            worker.fetch_full_text(self.URL)

    def test_redirects_are_followed(self):
        self.answers["/article"] = httpx2.Response(301, headers={"location": "/new"})
        self.answers["/new"] = httpx2.Response(200, text="<p>One</p>")
        self.assertEqual(worker.fetch_full_text(self.URL), "One")
        self.answers["/text"] = httpx2.Response(200, json={"text": "Two"})
        moved = httpx2.Response(301, headers={"location": "/text"})
        self.assertEqual(self.api(moved, full_content_api_text_path="text"), "Two")

    def api(self, response: httpx2.Response, link="https://s.example/a/12345", **config):
        self.answers["/api/12345"] = response
        feed = replace(
            self.feed,
            full_content_api_url_template="https://s.example/api/{id}",
            **config,
        )
        return worker.fetch_full_text_via_api(feed, {"link": link})

    def test_json_api(self):
        data = {"data": {"intro": "<p>One &amp; two</p>"}, "text": "<p>Three</p>"}

        def fetch(path, **config):
            response = httpx2.Response(200, json=data)
            return self.api(response, full_content_api_text_path=path, **config)

        self.assertEqual(fetch("data.intro, ,text"), "One & two\nThree")
        self.assertEqual(fetch("missing,data.x.y,text"), "Three")
        self.assertEqual(fetch("text", full_content_is_html=False), "<p>Three</p>")
        self.assertEqual(fetch("missing"), "")
        self.assertEqual(fetch(""), "")

    def test_xml_api(self):
        xml = "<a><Intro>&lt;p&gt;One&lt;/p&gt;</Intro>\n<text>Two\nlines</text></a>"

        def fetch(path):
            return self.api(
                httpx2.Response(200, text=xml),
                full_content_api_format="xml",
                full_content_api_text_path=path,
            )

        self.assertEqual(fetch("intro,,missing,text"), "One\nTwo lines")
        self.assertEqual(fetch(""), "Two lines")
        self.assertEqual(fetch("missing"), "")

    def test_api_errors_and_entries_without_a_number(self):
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            self.api(httpx2.Response(500))
        self.requests.clear()
        self.assertEqual(self.api(httpx2.Response(500), link="/a/1234"), "")
        self.assertEqual(worker.fetch_full_text_via_api(self.feed, {}), "")
        self.assertEqual(self.requests, [])

    def test_article_number_from_link_or_guid(self):
        for entry, expected in (
            ({"link": "https://s.example/2026/55555?x=66666"}, "55555"),
            ({"link": "https://s.example/a", "guid": "id-77777"}, "77777"),
            ({"link": "https://s.example/2026"}, ""),
        ):
            with self.subTest(entry):
                self.assertEqual(worker.extract_article_id(entry), expected)

    def test_sections(self):
        text = "Menu\nIntro\nhello\n\nworld\nAds\nIOC\n1.2.3.4\n"
        wanted = "Intro\n\nhello\n\nworld\nAds\n\nIOC\n\n1.2.3.4"
        self.assertEqual(worker.extract_sections(text, ["IOC", " Intro "]), wanted)
        self.assertEqual(worker.extract_sections(text, ["Missing"]), text)
        self.assertEqual(worker.extract_sections(text, [" "]), text)
        self.assertEqual(worker.extract_sections("", ["IOC"]), "")


class DeepLTests(HttpTestCase):
    def setUp(self):
        super().setUp()
        self.patch("worker.DEEPL_API_KEY", "k1")
        self.patch("worker.DEEPL_ENDPOINT", "https://deepl.example/v2")

    def test_request_and_answer(self):
        answer = {"translations": [{"text": "a"}, {}]}
        self.answers["/v2"] = httpx2.Response(200, json=answer)
        translated = worker.deepl_translate_sync(["x", "y"], "uk", "EN")
        self.assertEqual(translated, ["a", ""])
        self.assertEqual(
            self.requests[0].headers["authorization"], "DeepL-Auth-Key k1"
        )
        self.assertEqual(
            self.sent(), {"text": ["x", "y"], "target_lang": "EN", "source_lang": "UK"}
        )
        self.answers["/v2"] = httpx2.Response(200, json=answer)
        worker.deepl_translate_sync(["x"], "auto", "EN")
        self.assertNotIn("source_lang", self.sent())

    def test_a_used_up_quota_is_told_from_other_errors(self):
        for status, text, quota in (
            (456, "", True),
            (400, "Quota exceeded", True),
            (500, "oops", False),
        ):
            with self.subTest(status):
                self.answers["/v2"] = httpx2.Response(status, text=text)
                with self.assertRaisesRegex(RuntimeError, str(status)) as caught:
                    worker.deepl_translate_sync(["x"], "auto", "EN")
                self.assertEqual(
                    isinstance(caught.exception, worker._DeepLQuotaExceeded), quota
                )


class LibreTranslateTests(HttpTestCase):
    def setUp(self):
        super().setUp()
        self.endpoint = self.patch("worker._lt_endpoint")
        self.endpoint.return_value = "http://lt.example/translate"

    def translate(self, **response):
        self.answers["/translate"] = httpx2.Response(**response)
        return worker.libretranslate_sync(["x"], "", "en")

    def test_request_and_answers(self):
        def answer(value):
            return self.translate(status_code=200, json={"translatedText": value})

        self.assertEqual(answer(["a", None]), ["a", ""])
        self.assertEqual(
            self.sent(),
            {"q": ["x"], "source": "auto", "target": "en", "format": "text"},
        )
        self.patch("worker.LIBRETRANSLATE_API_KEY", "k2")
        self.assertEqual(answer("ab"), ["ab"])
        self.assertEqual(self.sent()["api_key"], "k2")

    def test_errors(self):
        with self.assertRaisesRegex(RuntimeError, "error 403: no key"):
            self.translate(status_code=403, text="no key")
        with self.assertRaisesRegex(RuntimeError, "missing translatedText"):
            self.translate(status_code=200, json={"error": "x"})

    def test_language_detection(self):
        self.answers["/detect"] = httpx2.Response(200, json=[{"language": "uk"}])
        self.assertEqual(worker._lt_detect("x" * 6000), "uk")
        self.assertEqual(self.sent(), {"q": "x" * 5000})
        for bad in (
            httpx2.Response(200, json=[]),
            httpx2.Response(200, text="<html>"),
            httpx2.Response(403, json={"error": "x"}),
            httpx2.ConnectError("down"),
        ):
            with self.subTest(bad):
                self.answers["/detect"] = bad
                self.assertEqual(worker._lt_detect("x"), "auto")

    def test_waits_until_the_service_is_ready(self):
        answers = [httpx2.ConnectError("down"), httpx2.Response(503)]
        ready = [*answers, httpx2.Response(200)]

        def answer(_request):
            response = ready.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        self.patch(
            "worker.httpx2.Client",
            lambda **_: REAL_CLIENT(transport=httpx2.MockTransport(answer)),
        )
        self.assertTrue(worker._lt_ready())
        self.assertEqual(ready, [])
        self.assertFalse(worker._lt_ready(timeout_seconds=0))


class EndpointTests(unittest.TestCase):
    def test_the_path_is_added_if_missing(self):
        for value in ("http://x", "http://x/", "http://x/translate", " http://x "):
            with (
                self.subTest(value),
                mock.patch("worker.LIBRETRANSLATE_ENDPOINT", value),
            ):
                self.assertEqual(worker._lt_endpoint(), "http://x/translate")
        with (
            mock.patch("worker.LIBRETRANSLATE_ENDPOINT", " "),
            self.assertRaisesRegex(RuntimeError, "not set"),
        ):
            worker._lt_endpoint()


class ImageTests(unittest.TestCase):
    def test_embedded_images_are_stored(self):
        data = base64.b64encode(b"image").decode()
        # sha256 of "image"
        name = "6105d6cc76af400325e94d588ce511be5bfdbb73b437dc51eca43917d7a43e3d"
        for mime, extension in (
            ("png", "png"),
            ("jpeg", "jpg"),
            ("svg+xml", "svg"),
            ("x-odd", "bin"),
        ):
            with self.subTest(mime):
                text = worker.html_to_text(
                    f'a<img alt="x" src="data:image/{mime};base64,{data}">b'
                )
                self.assertEqual(text, f"a [[[IMGURL:{name}.{extension}]]] b")
                path = Path(app.CFG.image_dir) / f"{name}.{extension}"
                self.assertEqual(path.read_bytes(), b"image")

    def test_other_images_keep_their_address(self):
        for src in ("https://x.example/a.png?b=1", "data:image/png;base64,A"):
            with self.subTest(src):
                text = worker.html_to_text(f"<img src='{src}'>")
                self.assertEqual(text, f"[[[IMG:{src}]]]")


class HeartbeatTests(unittest.TestCase):
    def test_deadline(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("worker.HEARTBEAT_FILE", f"{tmp}/heartbeat"),
        ):
            self.assertFalse(worker.heartbeat_ok())
            worker.heartbeat(60)
            self.assertTrue(worker.heartbeat_ok())
            worker.heartbeat(-60)
            self.assertFalse(worker.heartbeat_ok())
            Path(worker.HEARTBEAT_FILE).write_text("x", encoding="utf-8")
            self.assertFalse(worker.heartbeat_ok())

    def test_a_failed_write_is_only_logged(self):
        with (
            mock.patch("worker.HEARTBEAT_FILE", "/missing/heartbeat"),
            mock.patch("worker.log_once") as log,
        ):
            worker.heartbeat(60)
        log.assert_called_once()


if __name__ == "__main__":
    unittest.main()
