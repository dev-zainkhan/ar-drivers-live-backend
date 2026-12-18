r"""Download the EasyOCR models used to read sign boards (English + Urdu), about 300 MB,
into server/weights/easyocr/. Run once: .venv\Scripts\python.exe server\tools\download_ocr_models.py
(The Urdu model is 215 MB, too big for GitHub, so it is downloaded here instead.)"""
from pathlib import Path

import easyocr

OUT = Path(__file__).resolve().parents[1] / "weights" / "easyocr"
OUT.mkdir(parents=True, exist_ok=True)
easyocr.Reader(["ur", "en"], gpu=False, model_storage_directory=str(OUT), verbose=True)
print("OCR models ready in", OUT)
