# Python usage

Download the model once (see [installation](installation.md#the-model-download)):

```python
import bugcrop

bugcrop.download("nano")  # does nothing if it is already downloaded
```

Then create a `Cropper`:

```python
from bugcrop import Background, Cropper, Device

cropper = Cropper(
    device=Device.AUTO,  # CPU; Device.GPU for CUDA, CoreML or DirectML
    padding=0.1,  # margin, as a fraction of the organism's longer side
    background=Background.KEEP,  # or TRANSPARENT, WHITE, BLACK, Background.rgb(r, g, b)
    threshold=0.5,  # lowest confidence of an organism to crop
    square=True,  # square crops
)
```

Creating a `Cropper` loads the model; it never downloads it. A missing model
(`ModelNotFoundError`) or GPU problems are raised here, not in the middle of a batch. One
cropper can be shared between threads.

## Processing images

`process` takes a path to an image or to a folder, a PIL image, a NumPy array, or any
iterable of these. It returns the results lazily, **in input order**:

```python
for result in cropper.process("collection/"):
    result.save_crops("crops/")  # one file per organism
    result.save("images/")  # the smallest crop holding all of them
```

- Folders are walked recursively in path order. Hidden files and files that are not
  images (`.jpg .jpeg .png .tif .tiff .webp .bmp`) are skipped.
- A `str` is always a path.
- Arrays must be `H x W x 3`, `uint8`, in **RGB** order. OpenCV loads images as BGR:
  convert them first with `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`.

For a single image, `process_one` returns its `Result` directly:

```python
result = cropper.process_one("specimen.jpg")
print(len(result.crops), "organisms")
```

### Unreadable images

By default the first unreadable image raises `ImageReadError`. With `skip_errors=True`
it is logged, recorded and skipped:

```python
stream = cropper.process("collection/", skip_errors=True)
for result in stream:
    result.save_crops("crops/")
for source, error in stream.failures:
    print("could not read", source, error)
```

Images that failed never appear as results, so "nothing found" (an empty `crops`) always
means the image was read.

### Progress bars

The library never prints. Wrap the stream with your progress bar of choice, for example
[tqdm](https://tqdm.github.io/):

```python
from pathlib import Path

from tqdm import tqdm

paths = sorted(Path("photos").glob("*.jpg"))
for result in tqdm(cropper.process(paths), total=len(paths)):
    result.save_crops("crops/")
```

Log messages go to the standard `logging` logger named `"bugcrop"`. The model download
always prints its progress to standard error.

## Results and crops

Each `Result` holds the upright RGB `image`, its `size`, its `source` path (`None` for
images in memory) and its `crops`, most confident first. Each `Crop` has:

| Attribute | Meaning |
|---|---|
| `index` | position among the image's organisms; 0 is the most confident |
| `score` | the model's confidence, between 0 and 1 |
| `bbox` | the organism's tight box in the original image (`x0, y0, x1, y1`, `x1`/`y1` exclusive) |
| `region` | the crop's window in the original image; it may extend past the image when the background is replaced |
| `image` | the crop: RGB, or RGBA with `Background.TRANSPARENT` |
| `mask` | the organism's pixels over the crop, as a boolean array |

`image` and `mask` are computed only when first used, so iterating over results without
touching them costs almost nothing.

## Saving

| Call | File |
|---|---|
| `result.save(dir)` | `{stem}{ext}` |
| `result.save_crops(dir)` or `crop.save(dir)` | `{stem}_{index:02d}{ext}`, such as `IMG_0042_00.jpg` |
| images given in memory | the stem is `image_{index:06d}` |
| `name="..."` | replaces the stem |

- The format is the source's. Images in memory, and transparent crops of formats
  without an alpha channel, are written as PNG. Choose another with
  `format="png" | "jpeg" | "webp" | "tiff"`.
- ICC profile, DPI and EXIF are kept; the orientation tag is reset, because the pixels
  are already upright.
- JPEG is written at quality 95 without colour subsampling.
- When the input is a folder, its subfolders are mirrored in the output, so files with
  the same name never collide.
- Existing files are overwritten; output folders are created as needed.
- `result.save` with no organism found writes the original image, copying its bytes when
  the format stays the same.

## Crop geometry

- The crop always contains the whole organism, plus `padding` × its longer side on each
  side.
- With `Background.KEEP` the crop stays inside the image: near an edge it shifts rather
  than shrinks. An organism longer than the image's shorter side gets a rectangle.
- With any other background the padding is exact and the area outside the image is
  filled with the background.
- Each pixel belongs to at most one organism. With a replaced background, neighbours
  disappear from each other's crops.
- Organisms touching the edge of the photo are kept.

## Environment variables

| Variable | Effect |
|---|---|
| `BUGCROP_CACHE_DIR` | Where models are stored, instead of the per-user cache folder |

On clusters without internet access, run `bugcrop download nano` once on a node that has
access with `BUGCROP_CACHE_DIR` set to a shared folder, then set the same variable on the
other nodes.
