#!/usr/bin/env python3
import re
from pathlib import Path


def bump_render_version(path: Path) -> str:
    data = path.read_text(encoding="utf-8")
    # Keep a trailing comment, as in config.yaml.example.
    pattern = (
        r"^([ \t]*render_version:[ \t]*)[\"']?([A-Za-z0-9._-]+)[\"']?([ \t]*(?:#.*)?)$"
    )
    m = re.search(pattern, data, re.MULTILINE)
    current = m.group(2) if m else "v1"
    m2 = re.search(r"^(.*?)(\d+)$", current)
    if m2:
        prefix, num = m2.group(1), int(m2.group(2))
        new = f"{prefix}{num + 1}"
    else:
        new = f"{current}-1"

    if m:
        data = re.sub(pattern, rf'\g<1>"{new}"\g<3>', data, flags=re.MULTILINE)
    else:
        data = re.sub(
            r"^(cache:[ \t]*(?:#.*)?)$",
            rf'\g<1>\n  render_version: "{new}"',
            data,
            flags=re.MULTILINE,
        )
    path.write_text(data, encoding="utf-8")
    return new


def main() -> None:
    cfg_path = Path("config.yaml")
    if not cfg_path.exists():
        raise SystemExit("config.yaml not found")
    new = bump_render_version(cfg_path)
    print(new)


if __name__ == "__main__":
    main()
