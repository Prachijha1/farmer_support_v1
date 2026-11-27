"""Build a searchable local index for the two BAU PDFs."""
import argparse
import json
from hashlib import file_digest
from pathlib import Path

import pymupdf

from farmer_supporter import BAU_PDFS, ROOT


def index_pdf(path, tessdata):
    cache = ROOT / f".{path.stem}.ocr.json"
    with path.open("rb") as source:
        fingerprint = file_digest(source, "sha256").hexdigest()
    saved = json.loads(cache.read_text()) if cache.exists() else {}
    pages = saved["pages"] if saved.get("sha256") == fingerprint else {}
    with pymupdf.open(path) as document:
        for i, page in enumerate(document, 1):
            if str(i) in pages:
                continue
            text = page.get_text(sort=True)
            if not text.strip():
                result = page.get_textpage_ocr(
                    language="hin+eng", dpi=240, full=True, tessdata=str(tessdata),
                )
                text = page.get_text(textpage=result, sort=True)
            pages[str(i)] = text.strip()
            temporary = cache.with_suffix(".tmp")
            temporary.write_text(json.dumps({"sha256": fingerprint, "pages": pages}, ensure_ascii=False))
            temporary.replace(cache)
            print(f"{path.name}: page {i}/{len(document)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", type=Path, default=ROOT / ".bau-ocr-data")
    args = parser.parse_args()
    if not all((args.tessdata / f"{lang}.traineddata").is_file() for lang in ("hin", "eng")):
        parser.error("--tessdata must contain hin.traineddata and eng.traineddata")
    for pdf in BAU_PDFS:
        index_pdf(pdf, args.tessdata)
