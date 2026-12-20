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

`bugcrop crop` saves every organism found in the inputs. `INPUT` is any number of image
files or folders; folders are walked recursively and their subfolders mirrored in
`OUTPUT`.

```bash
bugcrop crop photos/ -o crops/
bugcrop crop drawer1.tif drawer2.tif -o crops/ --background white --padding 0.2
bugcrop crop collection/ -o out/ --save both --format png --skip-errors
```

### Options

| Option | Default | Effect |
|---|---|---|
| `-o`, `--output` | required | Output folder, created if needed |
| `--device auto\|cpu\|gpu` | `auto` | Where the model runs; `auto` is the CPU |
| `--padding X` | `0.1` | Margin around each organism, as a fraction of its longer side |
| `--background B` | `keep` | `keep`, `transparent`, `black`, `white`, `R,G,B` or `#RRGGBB` |
| `--threshold T` | `0.5` | Lowest confidence of an organism to crop, between 0 and 1 |
| `--no-square` | | Crop rectangles instead of squares |
| `--save organisms\|images\|both` | `organisms` | One file per organism, one per image (the smallest crop holding all of them), or both in the subfolders `organisms/` and `images/` |
| `--format png\|jpeg\|webp\|tiff` | the input's | Output format |
| `--skip-errors` | | Record unreadable images in the manifest and go on |
| `-q`, `--quiet` | | Print nothing but errors |

### The manifest

Every run writes `OUTPUT/manifest.csv`, with one row per file written, per image without
organisms and per image that could not be read:

| Column | Content |
|---|---|
| `source` | the input file |
| `output` | the file written, relative to `OUTPUT`; empty if none |
| `kind` | `organism` or `image` |
| `index` | the organism's position in its image (0 = most confident) |
| `score` | the model's confidence |
| `x0, y0, x1, y1` | the organism's tight box in the source image; for `image` rows, the box holding every organism |
| `status` | `cropped`, `empty` (no organism found) or `error` |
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
