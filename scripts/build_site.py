"""Build site/index.html from the committed derived data in docs/data."""

import json
from pathlib import Path

from mm.site import build_html


def main() -> None:
    d = {p.stem: json.loads(p.read_text()) for p in sorted(Path("docs/data").glob("*.json"))}
    out = Path("site/index.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(build_html(d), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
