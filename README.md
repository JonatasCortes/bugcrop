# bugcrop

[![CI](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml/badge.svg)](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml)
[![Docs](https://github.com/JonatasCortes/bugcrop/actions/workflows/docs.yml/badge.svg)](https://jonatascortes.github.io/bugcrop/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/JonatasCortes/bugcrop/blob/main/LICENSE)

**Detect insects and other small invertebrates in images and crop each one.**

`bugcrop` finds every insect-like organism in an image, makes a padded square crop around
each of them and, optionally, replaces the background so that every crop shows a single
organism. It handles natural history collections (pinned specimens, labels, drawers) as
well as field photos, traps and microscope images, on a laptop CPU or on a high-end GPU.

> [!NOTE]
> This is an early release (0.x). The API may still change between minor versions; every
> change is listed in the [changelog](https://github.com/JonatasCortes/bugcrop/blob/main/CHANGELOG.md).

## Installation

```bash
pip install bugcrop
```

Python 3.11 or newer, on Windows, macOS or Linux. The first run downloads the model
(130 MB) into a per-user cache. GPU setup is described in the
[installation guide](https://jonatascortes.github.io/bugcrop/installation/).

## Quickstart

From the command line:

```bash
bugcrop crop photos/ -o crops/
```

Every organism found in `photos/` (and its subfolders) becomes one image in `crops/`,
and `crops/manifest.csv` lists each crop with its source, score and position.

From Python:

```python
from bugcrop import Background, Cropper

cropper = Cropper(padding=0.2, background=Background.WHITE)

for result in cropper.process("photos/"):
    result.save_crops("crops/")  # one image per organism
    for crop in result.crops:  # empty when nothing was found
        print(result.source, crop.index, crop.score, crop.bbox)
```

## Highlights

- **One interface** for a single image or a whole collection, processed lazily in input
  order with bounded memory.
- **Finds small organisms in large images** by also looking at overlapping tiles, and
  refines each mask in a close-up window.
- **Never cuts the organism**: square crops with configurable padding.
- **Background** kept, made transparent, or replaced by a colour, with one organism per
  crop and soft edges.
- **Lightweight**: only `numpy`, `Pillow` and `onnxruntime` at runtime. No PyTorch.
- **Windows, macOS and Linux**, CPU by default, with optional NVIDIA, DirectML and Apple
  GPU support.

## Documentation

<https://jonatascortes.github.io/bugcrop/>

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/JonatasCortes/bugcrop/blob/main/CONTRIBUTING.md) and the
[Code of Conduct](https://github.com/JonatasCortes/bugcrop/blob/main/CODE_OF_CONDUCT.md).

## Citation

If you use `bugcrop` in your research, please cite it using the metadata in
[CITATION.cff](https://github.com/JonatasCortes/bugcrop/blob/main/CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

- **Code**: [Apache License 2.0](https://github.com/JonatasCortes/bugcrop/blob/main/LICENSE).
- **Model weights**: [CC BY-NC-SA 4.0](https://huggingface.co/Jont1s/bugcrop-models), because part of the training data carries that
  license. The weights are intended for academic and other non-commercial use.
