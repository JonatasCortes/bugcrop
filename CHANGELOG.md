# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Model weights
are versioned separately; every release notes which model it uses.

## [Unreleased]

### Added

- The Zenodo DOI (10.5281/zenodo.25455726) in the README, the documentation and
  `CITATION.cff`.

### Changed

- `Candidates.filter` is faster on photos where an organism is large, such as a single
  specimen: it no longer searches that organism again in a window that would be the whole
  photo, a pass that repeated the first one. The results are the same.
- `Model.detect` is faster on large photos that show only large organisms, such as a
  single specimen: it no longer searches them in tiles, which are there for small
  organisms. Mask AP on the 233 reference photos is unchanged (78.2 to 78.3), and so is
  how many organisms are found on flatbug's validation images.

## [0.2.0] - 2026-12-20

A new interface that separates getting the model, finding organisms, choosing them and
cutting them out. It replaces `Cropper`; before version 1.0 the interface may still change.

### Added

- `bugcrop.download("nano")` and the `bugcrop download nano` command download the model,
  showing the progress. A model already downloaded is not downloaded again, unless
  `force=True` (`--force`) asks for it.
- `bugcrop.load("nano", device="auto")` loads a downloaded model.
- `ModelNotFoundError`, raised when a model is used before being downloaded.
- `Model.detect(image)` returns a `Photo` with every `candidate` the model saw (score at
  least 0.1), most confident first, so a photo where nothing passes the threshold still
  shows how close it came. `Model.detect_many(source)` does the same for folders and lists,
  in input order, reading images ahead in threads.
- `Candidates.filter(threshold, keep_best=False)` keeps the organisms scoring at least
  `threshold` and refines only those; `keep_best=True` also keeps the most confident one
  when nothing passes. Each `Organism` has its `index` (rank in the photo, from 1),
  `score`, `bbox` and `mask`.
- `Organism.crop(padding, background, square)` cuts one organism out of its photo;
  `Candidates.crop(...)` cuts one picture holding all of them. `background` also takes
  text: `"keep"`, `"transparent"`, `"white"`, `"black"`, `"#RRGGBB"` or `"R,G,B"`.
- `Crop.save(path)` writes to the path you choose, in the format of its extension
  (`.png`, `.jpg`, `.webp`, `.tif`, `.bmp`), creating missing folders.
- `bugcrop crop --keep-best` and `--model`. For an image where nothing passes the
  threshold, the manifest now gives the best candidate's score.

### Changed

- The model is no longer downloaded on first use: download it explicitly first.
- `bugcrop crop` numbers each organism by its rank in the photo, from 1 (`bee_01.jpg`),
  and its manifest has no `kind` column any more. `--threshold` accepts 0 and 1.

### Removed

- `Cropper`, `Result` and `ResultStream`, replaced by `load`, `Model.detect`,
  `Candidates.filter` and `Organism.crop`. The library no longer names files: you choose
  every path.
- `bugcrop crop --save`: the command saves one file per organism.
- The `BUGCROP_OFFLINE` environment variable: only an explicit download uses the network.

### Fixed

- On Windows, a download that starts just as another process finishes one no longer fails
  with a permission error on the cache's lock file.

### Model

- `bugcrop-nano-1-fp16`: the same weights as `bugcrop-nano-1`, stored in half precision
  and computed in full precision, so the download is 68 MB instead of 130 MB with the same
  results (mask AP 78.2 on the 233 reference photos) and the same speed.

## [0.1.0] - 2026-12-19

First release.

### Added

- `Cropper`, which finds every insect and other small invertebrate in images and returns
  one `Result` per image, with one `Crop` per organism. It accepts image files, folders
  (walked recursively), PIL images, NumPy arrays and lists of them, and returns results
  lazily in input order.
- Square crops with configurable padding around the whole organism, with the background
  kept, made transparent or replaced by a solid colour (`Background`).
- Saving in the source's format, keeping its ICC profile, DPI and EXIF, with the input's
  subfolders mirrored in the output.
- The `bugcrop crop` command, which saves the crops and a `manifest.csv` describing every
  crop, every image without organisms and every image that could not be read.
- Large images are also searched in overlapping tiles, so small organisms in drawers are
  found, and each organism's outline is refined in a close-up window.
- `Device.GPU` for NVIDIA (CUDA), Apple Silicon (Core ML) and Windows (DirectML) GPUs. When
  no accelerator is usable, the error gives the command that installs one; a warning
  explains how to fix conflicting ONNX Runtime packages.
- The model is downloaded once into a per-user cache and verified by checksum;
  `BUGCROP_CACHE_DIR` moves the cache and `BUGCROP_OFFLINE=1` forbids network access.

### Model

- `bugcrop-nano-1`: an RF-DETR segmentation model (Nano), published on the
  [Hugging Face Hub](https://huggingface.co/Jont1s/bugcrop-models) under CC BY-NC-SA 4.0.
  Mask AP 78 on 233 hand-checked photos never used in training; see
  [how it works](https://jonatascortes.github.io/bugcrop/how-it-works/) for the results by
  kind of photo and the known limitations.

[Unreleased]: https://github.com/JonatasCortes/bugcrop/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/JonatasCortes/bugcrop/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/JonatasCortes/bugcrop/releases/tag/v0.1.0
