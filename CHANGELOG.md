# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Model weights
are versioned separately; every release notes which model versions it uses.

## [Unreleased]

### Added

- Project skeleton: packaging, development tooling and CI on Windows, macOS and Linux.
- Documentation site, contribution guidelines and release workflow.
- Public types: `Device`, `Background`, `BBox` and the exceptions.
- Model download into a per-system cache, checked by sha256 and safe for parallel jobs
  (`BUGCROP_CACHE_DIR`, `BUGCROP_OFFLINE`); GPU selection that fails loudly, with the
  command to install a GPU runtime; a warning when several ONNX Runtime packages conflict.
- The Nano detector, published on the Hugging Face Hub: one pass, tiles for large images
  and window refinement, with soft masks and one organism per pixel. Organisms touching
  the image edge are kept.
- Crop windows that never cut the organism, with exact padding when the background is
  replaced, and crops with the background kept, transparent or a solid color.
- `Cropper`, with `process` (a file, a folder walked recursively, images in memory or an
  iterable of them; results in input order, unreadable images optionally skipped) and
  `process_one`; `Result` and `Crop`, which save crops in the source's format with its
  ICC profile, DPI and EXIF, mirroring the input's subfolders.
- The `bugcrop crop` command (also `python -m bugcrop`), which writes a `manifest.csv`
  describing every crop, image without organisms and unreadable image.
- User guide pages for the Python API and the command line, and end-to-end tests with the
  real model on public-domain photos, run in CI and on every platform before a release.
