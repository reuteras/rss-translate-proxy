"""Test setup: app.py loads config.yaml from the working directory on import,
so give it a throwaway one before any test module imports it."""

import atexit
import os
import tempfile

_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
atexit.register(_tmp.cleanup)

for _name in ("DEEPL_API_KEY", "LIBRETRANSLATE_API_KEY"):
    os.environ.pop(_name, None)

with open(os.path.join(_tmp.name, "config.yaml"), "w", encoding="utf-8") as _f:
    _f.write(f"""
translation:
  provider: libretranslate
  target_lang: EN
cache:
  sqlite_path: {_tmp.name}/cache.sqlite3
  image_dir: {_tmp.name}/images
feeds:
  - id: a
    name: Feed A
    source_url: http://source.invalid/a.xml
  - id: b
    name: Feed B
    source_url: http://source.invalid/b.xml
""")

_cwd = os.getcwd()
os.chdir(_tmp.name)
try:
    import app  # noqa: F401
finally:
    os.chdir(_cwd)
