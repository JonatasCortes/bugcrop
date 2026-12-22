# bugcrop

[![CI](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml/badge.svg)](https://github.com/JonatasCortes/bugcrop/actions/workflows/ci.yml)
[![Docs](https://github.com/JonatasCortes/bugcrop/actions/workflows/docs.yml/badge.svg)](https://jonatascortes.github.io/bugcrop/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25455726.svg)](https://doi.org/10.5281/zenodo.25455726)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/JonatasCortes/bugcrop/blob/main/LICENSE)

**Find every insect (and other small invertebrate) in your photos and save each one as its
own image.**

![Two photos, a pinned bee and a caterpillar on a post, each followed by its crop with the background kept, replaced by white and made transparent](docs/assets/example.jpg)

`bugcrop` is a Python library and a command-line tool for people who work with many
photos of small animals: natural history collections, field surveys, lab work. Give it a
photo or a folder of photos and it:

1. **finds** every organism in each photo, with a neural network that runs on an ordinary
   laptop;
2. **crops** each one into its own image: a square around the whole organism, with a
   margin you choose;
3. optionally **removes the background**, leaving the organism on white, black, any colour
   or transparency.

It never tells you *which* species it found: every organism is just "an organism".

## Installation

```bash
pip install bugcrop
```

It needs Python 3.11 or newer and runs on Windows, macOS and Linux. Then download the
model, once (68 MB):

```bash
bugcrop download nano
```

or, from Python, `bugcrop.download("nano")`. A GPU is optional; see the
[installation guide](https://jonatascortes.github.io/bugcrop/installation/).

## Quickstart

### From the command line

```bash
bugcrop crop photos/ -o crops/
```

Every organism found in `photos/` (and its subfolders) is saved as its own image in
`crops/`, and `crops/manifest.csv` lists each one: the photo it came from, the model's
confidence and its position in the photo. Some useful options:

```bash
bugcrop crop photos/ -o crops/ --background white --padding 0.2
bugcrop crop --help
```

### From Python

```python
import bugcrop

bugcrop.download("nano")  # once; afterwards it does nothing
model = bugcrop.load("nano")

for photo in model.detect_many("photos/"):  # one photo at a time, in order
    for organism in photo.candidates.filter(0.5):  # the organisms scoring >= 0.5
        crop = organism.crop(padding=0.2, background="white")
        crop.save(f"crops/{photo.path.stem}_{organism.index:02d}.jpg")
```

`photo.candidates` keeps everything the model saw, even below the threshold, so a photo
where nothing passes still tells you how close it came. See the
[Python guide](https://jonatascortes.github.io/bugcrop/usage/).

## What counts as an organism

Anything that looks like a "bug": insects, spiders, mites, scorpions, centipedes,
millipedes, woodlice, crabs and shrimps, snails and slugs, worms; at any life stage except
eggs (larvae, caterpillars, pupae, adults) and their moults. Pins, labels, scale bars and
colour charts in collection photos are not part of the organism: they disappear with the
background when you replace it.

## How well it works

The model was evaluated on 233 public photos it never saw during training, whose expected
results were checked by hand. On a laptop CPU it takes about one second per photo.

- **Works well**: specimens photographed in the lab or on a plain background, field photos,
  and collection drawers with dozens of specimens.
- **Usable, less precise**: pinned specimens (outlines are rougher, and the pin's head
  sometimes stays in the crop, as in the bee above).
- **Not reliable yet**: sticky traps covered in tiny insects, and groups that are not
  insects or spiders (crustaceans, millipedes, snails, worms, larvae), where some are
  missed and some false ones appear.

Always check a sample of the results before relying on them. The
[detailed results](https://jonatascortes.github.io/bugcrop/how-it-works/) explain how
the model works and where it fails.

## Documentation

<https://jonatascortes.github.io/bugcrop/>: installation, Python usage, the command line,
how it works and the API reference.

## Contributing

Bug reports, wrong detections (with sample images you may share) and pull requests are
welcome. See [CONTRIBUTING.md](https://github.com/JonatasCortes/bugcrop/blob/main/CONTRIBUTING.md)
and the [Code of Conduct](https://github.com/JonatasCortes/bugcrop/blob/main/CODE_OF_CONDUCT.md).

## Citation

If you use `bugcrop` in your research, please cite it, naming the version you used (`bugcrop
--version`) and the model (`nano`): each version runs a fixed version of the model weights,
so the two together say exactly what produced your crops. The metadata are in
[CITATION.cff](https://github.com/JonatasCortes/bugcrop/blob/main/CITATION.cff); GitHub's
"Cite this repository" button turns them into APA or BibTeX.

Every release is archived on Zenodo under the DOI
[10.5281/zenodo.25455726](https://doi.org/10.5281/zenodo.25455726), which covers all
versions. The Zenodo page also gives each version its own DOI: cite that one to name the
exact version you used.

## License

- **Code**: [Apache License 2.0](https://github.com/JonatasCortes/bugcrop/blob/main/LICENSE).
- **Model weights**: [CC BY-NC-SA 4.0](https://huggingface.co/Jont1s/bugcrop-models),
  because part of the training data carries that license. You may use the model for
  research, teaching and other **non-commercial** purposes.
- **Example photos** above: public domain (CC0), by BSW; A.R. Morphew and by kristinpiston,
  via [GBIF](https://www.gbif.org/).
