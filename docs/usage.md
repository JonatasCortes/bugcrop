# Python usage

Using `bugcrop` from Python takes four steps: get the model ready, find what is in each
photo, keep the organisms you want, and cut each one out.

```python
import bugcrop

bugcrop.download("nano")  # once; afterwards it does nothing
model = bugcrop.load("nano")

for photo in model.detect_many("collection/"):
    for organism in photo.candidates.filter(0.5):
        crop = organism.crop(padding=0.1, background="white")
        crop.save(f"crops/{photo.path.stem}_{organism.index:02d}.png")
```

## Getting the model ready

`bugcrop.download("nano")` downloads the model once (see
[installation](installation.md#the-model-download)). `bugcrop.load` opens it:

```python
model = bugcrop.load("nano", device="auto")
```

| `device` | Where the model runs |
|---|---|
| `"auto"` (default) | the CPU, which works everywhere |
| `"cpu"` | the CPU |
| `"gpu"` | an NVIDIA GPU (CUDA), an Apple Silicon GPU (Core ML) or any GPU on Windows (DirectML), whichever works first; see [GPU acceleration](installation.md#gpu-acceleration) |

Loading never downloads: a model that is not downloaded raises `ModelNotFoundError`, whose
message says how to download it. Problems with the GPU are raised here too, not in the
middle of a batch. One model can be shared between threads.

## Finding organisms

`model.detect` looks at one image: a path, a PIL image, or a NumPy array. It returns a
`Photo`:

```python
photo = model.detect("specimen.jpg")
photo.path  # Path("specimen.jpg"); None for an image given in memory
photo.image  # the image, upright and in RGB
photo.size  # (width, height)
photo.candidates  # what the model found, most confident first
```

`model.detect_many` does the same for a folder, a list of images, or a mix of both, and
gives the photos back one at a time, **in input order**:

```python
for photo in model.detect_many(["drawer1/", "drawer2/", "extra.jpg"]):
    print(photo.relative_path, len(photo.candidates.filter(0.5)))
```

- Folders are walked recursively in path order. Hidden files, and files that are not
  images (`.jpg .jpeg .png .tif .tiff .webp .bmp`), are skipped.
- `photo.relative_path` is the photo's path below the folder it was found in (just its
  name for a file given directly): handy to mirror the folder's layout when saving.
- A `str` is always a path.
- Arrays must be `H x W x 3`, `uint8`, in **RGB** order. OpenCV loads images as BGR:
  convert them first with `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`.
- Images are read ahead in a few threads while the model works. When you stop before the
  end, close the stream, or use it in a `with` block:

```python
with model.detect_many("collection/") as photos:
    first = next(photos)
```

### Unreadable images

By default the first unreadable image raises `ImageReadError`. With `skip_errors=True` it
is logged, recorded and skipped:

```python
photos = model.detect_many("collection/", skip_errors=True)
for photo in photos:
    ...
for source, error in photos.failures:
    print("could not read", source, error)
```

Images that failed never appear as photos, so a photo without organisms always means the
image was read.

### Progress bars

The library prints nothing but the model download. Wrap the stream with your progress bar
of choice, for example [tqdm](https://tqdm.github.io/):

```python
from pathlib import Path

from tqdm import tqdm

paths = sorted(Path("photos").glob("*.jpg"))
for photo in tqdm(model.detect_many(paths), total=len(paths)):
    ...
```

Warnings, such as a skipped image, go to the standard `logging` logger named `"bugcrop"`.

## Choosing the organisms

`photo.candidates` holds everything the model saw that may be an organism (a score of at
least 0.1), most confident first. It works like a tuple: `len(candidates)`,
`candidates[0]`, slices, `for organism in candidates`. Each `Organism` has:

| Attribute | Meaning |
|---|---|
| `index` | its rank among the photo's candidates, from 1 for the most confident |
| `score` | the model's confidence that it is an organism, between 0 and 1 |
| `bbox` | its tight box in the photo (`x0, y0, x1, y1`; `x1` and `y1` excluded) |
| `mask` | its pixels, as a boolean array over `bbox` |

`filter` keeps the organisms scoring at least a threshold (0.5 by default), and looks at
each of them again, more closely, so legs and antennae come out sharper. Duplicates are
dropped and every pixel goes to the most confident organism covering it. Scores and
indexes stay the same, so `organism.index` names the same organism whatever the threshold.

```python
organisms = photo.candidates.filter(0.5)
```

### When nothing passes the threshold

If your photos always hold an organism, an empty result is a miss. The candidates show how
close the model came:

```python
organisms = photo.candidates.filter(0.5)
if not organisms:
    best = photo.candidates[0].score if photo.candidates else 0.0
    print(photo.path, "best candidate:", round(best, 2))
```

Collected over a batch, these scores tell you whether a lower threshold would rescue the
misses. To always get something from such a photo, keep its best candidate:

```python
organisms = photo.candidates.filter(0.5, keep_best=True)
```

`keep_best` adds the most confident candidate only when nothing passes; a photo where the
model saw nothing at all still gives nothing. On our reference photos, the best candidate
of a photo where nothing passed was the organism in 5 cases out of 8.

## Cutting organisms out

`organism.crop` returns a `Crop`:

```python
crop = organism.crop(padding=0.1, background="keep", square=True)
crop.image  # the picture: RGB, or RGBA with a transparent background
crop.region  # its window in the photo
crop.mask  # the organism's pixels over the crop, as a boolean array
crop.save("crops/bee_01.png")
```

| Option | Default | Effect |
|---|---|---|
| `padding` | `0.1` | margin around the organism, as a fraction of its longer side |
| `background` | `"keep"` | `"keep"`, `"transparent"`, `"white"`, `"black"`, `"#RRGGBB"` or `"R,G,B"` |
| `square` | `True` | square crops; `False` follows the organism's shape |

`background` also accepts the constants of `Background`, such as `Background.WHITE` or
`Background.rgb(240, 240, 240)`.

To cut one picture holding several organisms, crop the `Candidates`:

```python
photo.candidates.filter(0.5).crop(background="white")
```

`image` and `mask` are computed only when first used.

### Crop geometry

- The crop always contains the whole organism, plus `padding` × its longer side on each
  side.
- With `background="keep"` the crop stays inside the photo: near an edge it shifts rather
  than shrinks. An organism longer than the photo's shorter side gets a rectangle.
- With any other background the padding is exact, and what lies outside the photo is
  filled with the background.
- Each pixel belongs to at most one organism. With a replaced background, neighbours
  disappear from each other's crops.
- Organisms touching the edge of the photo are kept.
- Candidates taken straight from `photo.candidates` are not refined: crop organisms
  given by `filter` for the sharpest outlines.

## Saving

`crop.save(path)` writes the crop where you say and returns the path. bugcrop never names
files for you.

- The format follows the extension: `.png`, `.jpg` or `.jpeg`, `.webp`, `.tif` or
  `.tiff`, `.bmp`. JPEG and BMP have no transparency, so a transparent crop must be PNG,
  WebP or TIFF.
- Missing folders are created; an existing file is replaced.
- The photo's ICC profile, DPI and EXIF are kept; the orientation tag is reset, because
  the pixels are already upright.
- JPEG is written at quality 95 without colour subsampling.

A layout that mirrors the input folders:

```python
from pathlib import Path

out = Path("crops")
for photo in model.detect_many("collection/"):
    folder = out / photo.relative_path.parent
    for organism in photo.candidates.filter(0.5):
        name = f"{photo.path.stem}_{organism.index:02d}.jpg"
        organism.crop().save(folder / name)
```

## Environment variables

| Variable | Effect |
|---|---|
| `BUGCROP_CACHE_DIR` | Where models are stored, instead of the per-user cache folder |

On clusters without internet access, run `bugcrop download nano` once on a node that has
access, with `BUGCROP_CACHE_DIR` set to a shared folder; then set the same variable on the
other nodes.
