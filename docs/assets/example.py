"""Draw ``example.jpg``, the figure of the README and the documentation.

Every crop in it is made by bugcrop itself, from the public-domain test photos in
``tests/e2e/data``. Run it from the repository root after changing the model or the crops::

    uv run python docs/assets/example.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import bugcrop
from bugcrop import Background, Cropper

ROOT = Path(__file__).resolve().parents[2]
PHOTOS = [ROOT / "tests/e2e/data/pinned-bee.jpg", ROOT / "tests/e2e/data/field-caterpillar.jpg"]
COLUMNS = [
    ("Original photo", None),
    ("Background.KEEP", Background.KEEP),
    ("Background.WHITE", Background.WHITE),
    ("Background.TRANSPARENT", Background.TRANSPARENT),
]
ROW, GAP, MARGIN, TITLE = 240, 16, 24, 40  # pixels


def fit(image: Image.Image, height: int) -> Image.Image:
    """Return ``image`` scaled down to ``height``."""
    image = image.copy()
    image.thumbnail((10 * height, height))
    return image


def on_checkerboard(image: Image.Image, cell: int = 12) -> Image.Image:
    """Show transparency the usual way: over a grey and white checkerboard."""
    board = Image.new("RGB", image.size, (255, 255, 255))
    draw = ImageDraw.Draw(board)
    for y in range(0, image.height, cell):
        for x in range(0, image.width, cell):
            if (x // cell + y // cell) % 2:
                draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=(220, 220, 220))
    board.paste(image, mask=image.getchannel("A"))
    return board


def main() -> None:
    """Crop each photo with each background and lay the results out in a grid."""
    bugcrop.download("nano")
    croppers = {bg: Cropper(background=bg, padding=0.15) for _, bg in COLUMNS if bg}
    rows: list[list[Image.Image]] = []
    for photo in PHOTOS:
        cells: list[Image.Image] = []
        for _, background in COLUMNS:
            if background is None:
                cells.append(fit(Image.open(photo).convert("RGB"), ROW))
                continue
            crop = croppers[background].process_one(photo).crops[0].image
            crop = fit(crop, ROW)
            cells.append(on_checkerboard(crop) if crop.mode == "RGBA" else crop)
        rows.append(cells)

    font = ImageFont.load_default(size=20)
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    widths = [
        max(max(row[i].width for row in rows), int(measure.textlength(title, font=font)) + 8)
        for i, (title, _) in enumerate(COLUMNS)
    ]
    width = sum(widths) + GAP * (len(widths) - 1) + 2 * MARGIN
    height = TITLE + len(rows) * ROW + (len(rows) - 1) * GAP + 2 * MARGIN
    figure = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(figure)
    x = MARGIN
    for i, (title, _) in enumerate(COLUMNS):
        centre = (x + widths[i] // 2, MARGIN + 10)
        draw.text(centre, title, fill=(40, 40, 40), font=font, anchor="mm")
        y = MARGIN + TITLE
        for row in rows:
            cell = row[i]
            figure.paste(cell, (x + (widths[i] - cell.width) // 2, y))
            y += ROW + GAP
        x += widths[i] + GAP
    figure.save(Path(__file__).with_name("example.jpg"), quality=85, optimize=True)


if __name__ == "__main__":
    main()
