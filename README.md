# FlatScan

Turn **photos of paper** into **straight, clean, searchable PDFs** - on your own computer, nothing uploaded.

Phone scanner apps do this, but many are online-only, add watermarks or want a subscription. FlatScan is free and offline.

1. **Finds the page** in the photo (even on a cluttered desk) and shows four blue corners you can drag if it guessed wrong.
2. **Flattens it** into a straight rectangle (like looking at the paper from straight above) and snaps to A4 / Letter / Legal / A5 when it looks like one.
3. **Cleans it:** removes shadows and uneven light, whitens the paper, darkens the writing. Four looks: Colour (cleaned), Greyscale, Black and white, or Original colours.
4. **Turns it upright** if you photographed it sideways or upside down.
5. **Makes the text searchable:** the PDF shows the clean picture, and the recognised text is hidden behind it, so you can search, select and copy words in any PDF reader.
6. Several photos become one multi-page PDF, in the order of your list.

<img width="1920" height="1048" alt="FS" src="https://github.com/user-attachments/assets/a86ba215-b83c-4486-bad4-3d8a6cdedf9b" />

<img width="1372" height="1052" alt="FS2" src="https://github.com/user-attachments/assets/ea9fddea-4307-4247-8222-50c6152f9761" />

## Install (Windows)

1. Download this folder (green **Code** button, then **Download ZIP**) and unzip it.
2. Double-click **`install_and_run.bat`**. The first time it sets itself up (a few minutes, needs internet once). Afterwards use **`run_flatscan.bat`**.
3. Optional: **`build_exe.bat`** makes a normal `FlatScan.exe` in the `dist` folder (see NOTICE.md about the PyMuPDF licence if you share it).

No Python on your computer? That's fine; the installer fetches a private one when needed.

## Use

- **Add photos…** or drop pictures / a folder onto the window.
- Click a photo in the list. Left: your photo with the page outline. Right: the live result.
- Drag a blue circle if the outline is off. **Find the page again** retries automatically; **Use the whole photo** skips cropping (for photos that are already flat, like a screenshot).
- **Turn left / Turn right** rotate one page if needed. Drag photos in the list to reorder.
- **Save as PDF…** or **Save as pictures…**. "Make the text searchable" is the slow part (a few seconds per page); turn it off for a quick PDF that is only a picture.

Command line: `python -m flatscan.cli photo1.jpg photo2.jpg -o scan.pdf --mode bw`  (`--no-ocr` for speed).

## How well does it work? (measured)

Tested on **fake phone photos I generated** (a page of known text, bent into perspective over wood / white desk / dark / grey backgrounds, with uneven light, hand shadows, blur, noise and JPEG damage), so the right answer was known. 3200x2400 pixel photos.

| Test | Result |
|---|---|
| Finding the page, 4 backgrounds x with/without shadow, 24 photos | corner overlap with the true page averaged **99.0%**, worst 97.8%, none wrong |
| Same, but **sideways and upside-down pages** (16 photos) | turned upright correctly **16 of 16** |
| Searchable text, share of words found in the PDF | **about 96%**, where reading the perfect, unphotographed page gives 94% (the test page is tiny text); so the photo pipeline loses almost nothing |
| Speed | about 5 seconds per page with text recognition, about 1 second without (measured on a 2-core cloud machine with 12-megapixel photos, no graphics card; a normal PC should be as fast or faster) |

Harder fake photos (24 each; same page-finding result, text-reading gets worse as the picture gets worse):

| Condition | Page found (overlap, worst) | Words found in the PDF |
|---|---|---|
| Normal | 99.0%, 97.8% | 95.7% (worst photo 87%) |
| Strong perspective (page seen at a steep angle) | 99.0%, 97.7% | 93.2% (worst 89%) |
| Blurry and noisy | 98.9%, 97.6% | 88.3% (worst 79%) |

So a sharp photo matters more than anything else for the searchable text.

**Not tested:** real paper photographed with a real phone (curled pages, books, folds, glare, handwriting, other languages, tables), Windows itself, and the `.exe` build. The numbers above come from my fake photos and only show the method works, not that it will on every real photo - please tell me what fails.

## Limits (honest list)

- **The page must be fully inside the photo**, with all four corners visible. If a corner is cut off, drag it by hand.
- **Curled or bent pages and open books are not unbent.** FlatScan assumes a flat sheet (straight edges); a curved page stays curved.
- A **white page on a white desk** works in my tests but is the weakest case; check the blue corners.
- **Glare and strong shadows across text** can hide words; the cleaning cannot invent what the camera never saw.
- Text recognition (RapidOCR) is built for printed Chinese and English; **other Latin languages mostly work, handwriting does not**. Very small text needs a high-resolution photo (hold the phone closer, not zoomed).
- "Level slightly crooked lines" is cosmetic and off by default: in tests it did not improve reading, and its angle guess is unreliable on sparse text.
- Photos larger than 4200 pixels are shrunk when loaded to keep memory sane.

## Files

`flatscan/detect.py` page finding · `warp.py` flattening · `enhance.py` cleaning · `ocr.py` reading text · `pdfout.py` PDF writing · `pipeline.py` all steps · `ui.py` window · `cli.py` command line · `tests/` (35 automatic tests, `python -m pytest`).

Licence: MIT. See NOTICE.md for the libraries used.
