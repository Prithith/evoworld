"""Build single self-contained HTML files that replay recorded runs."""

import json
from pathlib import Path
from typing import Any

_PLACEHOLDER = "__EVOWORLD_DATA__"


def _embed(template_name: str, payload: dict[str, Any]) -> str:
    template = (Path(__file__).parent / template_name).read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # never let data close the script tag
    return template.replace(_PLACEHOLDER, data)


def build_viewer_html(
    runs: list[dict[str, Any]], title: str = "EvoWorld MindSpace"
) -> str:
    """The plain replay viewer."""
    return _embed("viewer_template.html", {"title": title, "runs": runs})


def build_site_html(runs: list[dict[str, Any]], scenarios: list[dict[str, str]]) -> str:
    """The full story page. Each run needs a "group" naming its scenario id."""
    return _embed("site_template.html", {"runs": runs, "scenarios": scenarios})
