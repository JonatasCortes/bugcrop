# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Model weights
are versioned separately; every release notes which model it uses.

## [Unreleased]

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

### Changed

- The model is no longer downloaded on first use: download it explicitly first.

### Removed

- The `BUGCROP_OFFLINE` environment variable: only an explicit download uses the network.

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

[Unreleased]: https://github.com/JonatasCortes/bugcrop/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/JonatasCortes/bugcrop/releases/tag/v0.1.0
