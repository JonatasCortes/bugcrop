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
  and window refinement, with soft masks, one organism per pixel and an option to drop
  organisms touching the image edge.
- Crop windows that never cut the organism, with exact padding when the background is
  replaced, and crops with the background kept, transparent or a solid color.
