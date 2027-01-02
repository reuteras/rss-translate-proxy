# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2027-01-02

First release.

### Added

- Worker that fetches RSS/Atom feeds, translates new and changed items, and
  caches the result in SQLite
- Web app that serves the translated feeds as RSS and as web pages, with a
  page for each entry
- Translation with DeepL or LibreTranslate, falling back to LibreTranslate
  when DeepL has no key or its quota is used up
- Source and target languages per feed
- Protection of URLs, CVE IDs, hashes, IPv4 addresses, email addresses and
  preformatted blocks during translation
- Optional fetching of the full article instead of only the feed summary
- Local copies of images in feed content, served under `/images/`
- `/status` page with the last check, last success and current error per feed
- Docker Compose setup with healthchecks for the web app and the worker

[Unreleased]: https://github.com/reuteras/rss-translate-proxy/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/reuteras/rss-translate-proxy/releases/tag/v1.0.0
