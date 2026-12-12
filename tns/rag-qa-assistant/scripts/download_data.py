"""Download the Wikipedia articles used as the document set (run once).

Uses the MediaWiki API `extracts` endpoint to get clean plain text.
"""
import _path  # noqa: F401
import requests

from rag import config

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "rag-qa-assistant/1.0 (student capstone project)"}
ARTICLES = [
    "Renewable energy",
    "Solar power",
    "Wind power",
    "Hydroelectricity",
    "Geothermal energy",
    "Bioenergy",
    "Tidal power",
    "Energy storage",
]


def fetch(title: str) -> str:
    params = {
        "action": "query", "format": "json", "formatversion": 2, "redirects": 1,
        "prop": "extracts", "explaintext": 1, "titles": title,
    }
    resp = requests.get(API, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    page = resp.json()["query"]["pages"][0]
    return f"{page['title']}\n\n{page['extract']}"


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    for title in ARTICLES:
        text = fetch(title)
        out = config.DATA_DIR / f"{title.replace(' ', '_')}.txt"
        out.write_text(text, encoding="utf-8")
        print(f"saved {out.name:28s} {len(text):>7,} chars")


if __name__ == "__main__":
    main()
