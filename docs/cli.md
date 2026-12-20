# Command line

```bash
bugcrop download nano
bugcrop crop INPUT... -o OUTPUT [options]
```

`python -m bugcrop` works the same way.

## Downloading the model

`bugcrop download nano` downloads the model once (130 MB), showing its progress; run again,
it does nothing. `--force` downloads it again. `bugcrop crop` needs the model downloaded
first.

## Cropping

`bugcrop crop` saves every organism found in the inputs, one file each. `INPUT` is any
number of image files or folders; folders are walked recursively and their subfolders
mirrored in `OUTPUT`. Each organism of `photo.jpg` is saved as `photo_01.jpg`,
`photo_02.jpg` and so on, numbered by its rank in the photo (01 is the most confident).

```bash
bugcrop crop photos/ -o crops/
bugcrop crop drawer1.tif drawer2.tif -o crops/ --background white --padding 0.2
bugcrop crop collection/ -o out/ --format png --keep-best --skip-errors
```

### Options

| Option | Default | Effect |
|---|---|---|
| `-o`, `--output` | required | Output folder, created if needed |
| `--model nano` | `nano` | The model to run; it must be downloaded first |
| `--device auto\|cpu\|gpu` | `auto` | Where the model runs; `auto` is the CPU |
| `--padding X` | `0.1` | Margin around each organism, as a fraction of its longer side |
| `--background B` | `keep` | `keep`, `transparent`, `black`, `white`, `R,G,B` or `#RRGGBB` |
| `--threshold T` | `0.5` | Lowest confidence of an organism to crop, between 0 and 1 |
| `--keep-best` | | In a photo where nothing passes the threshold, crop the most confident candidate anyway |
| `--no-square` | | Crop rectangles instead of squares |
| `--format png\|jpeg\|webp\|tiff` | the input's | Output format; transparent crops of a JPEG or BMP become PNG |
| `--skip-errors` | | Record unreadable images in the manifest and go on |
| `-q`, `--quiet` | | Print nothing but errors |

### The manifest

Every run writes `OUTPUT/manifest.csv`, with one row per file written, per image without
organisms and per image that could not be read:

| Column | Content |
|---|---|
| `source` | the input file |
| `output` | the file written, relative to `OUTPUT`; empty if none |
| `index` | the organism's rank in its photo (1 = most confident), as in the file name |
| `score` | the model's confidence; for an `empty` row, the best candidate's score (empty if the model saw nothing), which shows how close the photo came to the threshold |
| `x0, y0, x1, y1` | the organism's tight box in the source image |
| `status` | `cropped`, `empty` (no organism passed the threshold) or `error` |
| `error` | why the image could not be read |

The manifest is written as the run goes, so an interrupted run still lists everything
it saved.

## Exit status

| Status | Meaning |
|---|---|
| 0 | Done; with `--skip-errors`, failed images are in the manifest |
| 1 | An image could not be read (without `--skip-errors`), the model could not be loaded, or its download failed |
| 2 | Invalid options |
| 130 | Interrupted (Ctrl+C) |
