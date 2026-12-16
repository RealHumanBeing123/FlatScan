# Third-party software

FlatScan's own code is MIT-licensed (see LICENSE). It uses these libraries; they are installed by `install_and_run.bat` and are not copied into this repository:

| Library | Used for | Licence |
|---|---|---|
| RapidOCR (`rapidocr-onnxruntime`) and its bundled PaddleOCR models | reading text; deciding if a page is upside down | Apache-2.0 |
| ONNX Runtime | running those models | MIT |
| OpenCV (`opencv-python-headless`) | finding the page, flattening, cleaning | Apache-2.0 |
| PyMuPDF | writing the PDF | **AGPL-3.0** (or a paid commercial licence from Artifex) |
| Pillow, NumPy | pictures, numbers | HPND, BSD |
| PySide6 | the window | LGPL-3.0 |

**About PyMuPDF:** it is AGPL-licensed. Using FlatScan yourself is fine. If you build `FlatScan.exe` with `build_exe.bat` and *give it to other people*, the AGPL applies to what you hand out (you must offer them the source code), or you need Artifex's commercial licence.
