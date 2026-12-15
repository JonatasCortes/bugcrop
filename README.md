# bugcrop

[![CI](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml/badge.svg)](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml)
[![Docs](https://github.com/JonatasCortes/bugcrop/actions/workflows/docs.yml/badge.svg)](https://jonatascortes.github.io/bugcrop/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Detect insects and other small invertebrates in images and crop each one.**

`bugcrop` finds every insect-like organism in an image, makes a padded square crop around
each of them and, optionally, replaces the background so that every crop shows a single
organism. It handles natural history collections (pinned specimens, labels, drawers) as
well as field photos, traps and microscope images, on a laptop CPU or on a high-end GPU.

> [!WARNING]
> `bugcrop` is under active development and has not been released yet.
> The API shown below is the planned one and may change before version 0.1.0.

## Planned usage

```python
from bugcrop import Background, Cropper, Device, Quality

cropper = Cropper(
    quality=Quality.BALANCED,
    device=Device.AUTO,
    padding=0.1,
    background=Background.KEEP,
)

for result in cropper.process("collection/"):
    result.save("out/images/")  # smallest crop that covers every organism
    for crop in result.crops:  # empty when nothing was found
        crop.save("out/organisms/")  # one image per organism
```

## Highlights

- **One interface** for a single image or millions, processed lazily with constant memory.
- **Quality levels** from fast CPU inference to maximum-accuracy GPU inference.
- **Never cuts the organism**: square crops with configurable padding, clamped to the image.
- **Background** kept, made transparent, or replaced by a colour, one organism per crop.
- **Lightweight**: only `numpy`, `Pillow` and `onnxruntime` at runtime. No PyTorch.
- **Windows, macOS and Linux**, Python 3.11+.

## Installation

```bash
pip install bugcrop
```

GPU setup for NVIDIA and Windows machines is described in the
[installation guide](https://jonatascortes.github.io/bugcrop/installation/).

## Documentation

<https://jonatascortes.github.io/bugcrop/>

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

If you use `bugcrop` in your research, please cite it using the metadata in
[CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

- **Code**: [Apache License 2.0](LICENSE).
- **Model weights**: CC BY-NC-SA 4.0, because part of the training data carries that
  license. The weights are intended for academic and other non-commercial use.
