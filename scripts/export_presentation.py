"""Export the executed notebook as an offline HTML presentation."""

import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
import nbformat
from nbconvert import HTMLExporter


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/bank_marketing_analysis.ipynb"
DESTINATION = ROOT / "outputs/reports/bank_marketing_presentation.html"

PRESENTATION_CSS = """
body { background: #f1f4f8; color: #172333; }
main { max-width: 1180px; margin: 24px auto; background: white; }
.jp-Notebook { padding: 28px 40px 48px; }
.jp-RenderedHTMLCommon { font-size: 17px; line-height: 1.55; }
.jp-RenderedHTMLCommon h1 { font-size: 2.1rem; color: #21344e; }
.jp-RenderedHTMLCommon h2 { font-size: 1.65rem; color: #21344e;
  padding-top: 18px; border-top: 2px solid #e4eaf1; }
.jp-RenderedHTMLCommon h3 { color: #34516f; }
.jp-RenderedHTMLCommon img { max-width: 100%; height: auto; }
.jp-RenderedHTMLCommon table { font-size: 14px; line-height: 1.35;
  margin: 12px auto 20px; max-width: 100%; }
.jp-RenderedHTMLCommon th, .jp-RenderedHTMLCommon td { padding: 7px 10px; }
.jp-OutputArea-output { overflow-x: auto; }
.jp-InputArea { margin: 8px 0 14px; }
.supporting-python { margin: 6px 0 12px; border: 1px solid #dbe3ec;
  border-radius: 6px; padding: 7px 12px; }
.supporting-python summary { cursor: pointer; color: #48617d; font-size: 14px; }
@media (max-width: 750px) {
  main { margin: 0; }
  .jp-Notebook { padding: 12px; }
  .jp-RenderedHTMLCommon { font-size: 15px; }
}
@media print {
  body { background: white; }
  main { margin: 0; }
  .supporting-python:not([open]) { display: none; }
  h2, h3 { break-after: avoid; }
  img, table { break-inside: avoid; }
}
"""


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if any(cell.execution_count is None for cell in code_cells):
        raise ValueError("Execute every notebook code cell before exporting.")
    if any(output.output_type == "error" for cell in code_cells for output in cell.outputs):
        raise ValueError("Notebook contains execution errors; HTML was not replaced.")
    exporter = HTMLExporter(template_name="lab", embed_images=True)
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    exporter.require_js_url = ""
    exporter.mathjax_url = ""
    body, _ = exporter.from_notebook_node(notebook)
    soup = BeautifulSoup(body, "html.parser")
    soup.title.string = "Bank Marketing | The Loss Functions"
    for script in soup.find_all("script"):
        script.decompose()
    style = soup.new_tag("style")
    style.string = PRESENTATION_CSS
    soup.head.append(style)
    rendered_code = soup.select("div.jp-CodeCell")
    if len(rendered_code) != len(code_cells):
        raise ValueError("Exported code-cell mapping does not match the notebook.")
    for rendered, cell in zip(rendered_code, code_cells):
        if "supporting-code" in cell.metadata.get("tags", []):
            input_wrapper = rendered.select_one(".jp-Cell-inputWrapper")
            if input_wrapper is not None:
                details = soup.new_tag("details", attrs={"class": "supporting-python"})
                summary = soup.new_tag("summary")
                summary.string = "Supporting Python (expand)"
                input_wrapper.wrap(details)
                details.insert(0, summary)
    for link in soup.find_all("a", href=True):
        parsed = urlsplit(link["href"])
        if not parsed.scheme and not parsed.netloc and parsed.path:
            target = (NOTEBOOK.parent / unquote(parsed.path)).resolve()
            if not target.is_file() or not target.is_relative_to(ROOT):
                raise ValueError(f"Broken notebook link: {link['href']}")
            relative = Path(os.path.relpath(target, DESTINATION.parent)).as_posix()
            link["href"] = relative + ("#" + parsed.fragment if parsed.fragment else "")
    if any(not image.get("src", "").startswith("data:image/") for image in soup.find_all("img")):
        raise ValueError("All presentation figures must be embedded for offline viewing.")
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(str(soup), encoding="utf-8")
    print(f"Exported {DESTINATION.relative_to(ROOT)} with embedded figures and expandable supporting code.")


if __name__ == "__main__":
    main()
