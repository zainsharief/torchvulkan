"""Build the GitHub Pages site from README.md: python docs/build.py <out_dir>."""

import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = "zainsharief/torchvulkan"
ROOT = Path(__file__).resolve().parent.parent


def render(markdown):
    request = urllib.request.Request(
        "https://api.github.com/markdown",
        data=json.dumps({"text": markdown, "mode": "gfm", "context": REPO}).encode(),
        headers={"Accept": "application/vnd.github+json"},
    )
    if token := os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request) as response:
        return response.read().decode()


def slug(text):
    text = re.sub(r"<[^>]+>", "", text).strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def main():
    out = Path(sys.argv[1])
    html = render((ROOT / "README.md").read_text())

    # GitHub proxies images through camo and wraps them in links to the proxy.
    html = re.sub(r'<a target="_blank" rel="noopener noreferrer nofollow" href="https://camo[^"]*">(<img[^>]*>)</a>', r"\1", html)
    html = re.sub(r'src="https://camo[^"]*" data-canonical-src="([^"]*)"', r'src="\1"', html)
    # Relative links point into the repository.
    html = re.sub(r'href="(?!https?:|#|mailto:)([^"]+)"', rf'href="https://github.com/{REPO}/blob/main/\1"', html)
    # GitHub adds heading anchors with JavaScript; give the headings real ids.
    html = re.sub(r"<(h[1-6])([^>]*)>(.*?)</\1>", lambda m: f'<{m[1]} id="{slug(m[3])}"{m[2]}>{m[3]}</{m[1]}>', html)

    out.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "docs" / "template.html").read_text()
    (out / "index.html").write_text(template.replace("<!-- README -->", html))
    shutil.copy(ROOT / "docs" / "sitemap.xml", out / "sitemap.xml")
    for verification in (ROOT / "docs").glob("google*.html"):
        shutil.copy(verification, out / verification.name)


if __name__ == "__main__":
    main()
