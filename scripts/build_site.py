"""Build the project page (``site/index.html``) from the README."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/pmalfa31-svg/tomato-grading-ml/blob/main/"

STYLE = """
:root { color-scheme: light; }
body { margin: 0; background: #fff; color: #1f1f1f;
  font: 1.0625rem/1.65 Charter, "Bitstream Charter", Cambria, Georgia, serif; }
main { max-width: 46rem; margin: 0 auto; padding: 3rem 1.25rem 5rem; }
h1 { font-size: 2rem; line-height: 1.25; margin: 0 0 .5rem; }
h2 { font-size: 1.4rem; margin: 2.75rem 0 .75rem; }
h3 { font-size: 1.12rem; margin: 2rem 0 .5rem; }
a { color: #1c5cab; }
img { display: block; max-width: 100%; height: auto; margin: 1.75rem auto .5rem; }
blockquote { margin: 1.25rem 0; text-align: center; font-size: 1.15rem; }
.scroll { overflow-x: auto; margin: 1.25rem 0; }
table { border-collapse: collapse; width: 100%; font-size: .92rem; line-height: 1.4;
  border-top: 1.5px solid #1f1f1f; border-bottom: 1.5px solid #1f1f1f; }
th, td { padding: .45rem .6rem; vertical-align: top; }
thead { border-bottom: 1px solid #1f1f1f; }
code { font-size: .86em; }
pre { background: #f6f6f6; padding: 1rem; overflow-x: auto; line-height: 1.45; }
"""


def build() -> Path:
    """Convert the README and copy its figures."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(r"^\[!\[Tests\].*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"<!--.*?-->\n", "", text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    body = body.replace("<table>", '<div class="scroll"><table>')
    body = body.replace("</table>", "</table></div>")
    body = re.sub(r'href="(?!https?:|#)', f'href="{REPOSITORY}', body)
    body = body.replace('src="docs/figures/', 'src="figures/')
    title = text.splitlines()[0].removeprefix("# ")
    page = (
        f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n<style>{STYLE}</style>\n</head>\n"
        f"<body>\n<main>\n{body}\n"
        f'<p><a href="https://github.com/pmalfa31-svg/tomato-grading-ml">Source code and data</a>'
        f"</p>\n</main>\n</body>\n</html>\n"
    )
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "docs" / "figures", site / "figures", dirs_exist_ok=True)
    output = site / "index.html"
    output.write_text(page, encoding="utf-8")
    return output


if __name__ == "__main__":
    print(build())
