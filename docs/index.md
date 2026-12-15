# bugcrop

**Detect insects and other small invertebrates in images and crop each one.**

`bugcrop` finds every insect-like organism in an image, makes a padded crop around each of
them and, optionally, replaces the background, so that each crop shows a single organism.
It works the same way on one image or on a whole collection, on a laptop CPU or on a
high-end GPU.

!!! warning "Work in progress"
    `bugcrop` is under active development and has not been released yet. The API described
    in these pages may still change before version 0.1.0.

## What counts as an organism

`bugcrop` uses a single class and never classifies taxonomically. It targets anything that
looks like a "bug":

- **all arthropods**: insects, spiders, scorpions, mites, harvestmen, centipedes,
  millipedes, woodlice, crabs, shrimps, crayfish;
- **gastropods**, with or without the animal: slugs, snails, empty shells;
- **annelids** and other macroscopic worms: earthworms, leeches, flatworms;
- every life stage except eggs (larvae, caterpillars, nymphs, pupae, cocoons, adults),
  and exuviae.

Pins, labels, scale bars and colour charts in collection images are never part of a crop's
organism mask.

## Designed for

- **Natural history collections**: pinned specimens with labels, drawers, bulk samples.
- **Field photos** with varied backgrounds.
- **Traps** (sticky and light traps), **stereo microscope** and **lab** images.

## Highlights

- One interface for single images and large batches, processed lazily with constant memory.
- Quality levels from fast CPU inference to maximum-accuracy GPU inference.
- Square crops with configurable padding that never cut the organism.
- Background kept, made transparent, or replaced by a colour, with one organism per crop.
- Three runtime dependencies: `numpy`, `Pillow` and `onnxruntime`. No PyTorch.
- Windows, macOS and Linux.
