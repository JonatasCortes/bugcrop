# How it works

This page explains what happens between a photo and its crops, what the model was trained
on, and how well it does on different kinds of photos. None of it is needed to use
`bugcrop`, but it helps to decide when to trust the results.

## From a photo to crops

1. **Reading.** The photo is opened with [Pillow](https://python-pillow.org/), turned
   upright according to its EXIF orientation, and converted to 8-bit RGB (CMYK, greyscale,
   16-bit and palette images included).
2. **Detection.** A neural network looks at the whole photo, shrunk to 312 × 312 pixels,
   and returns every organism it sees: a box, a confidence score between 0 and 1, and a
   mask (which pixels belong to the organism).
3. **Tiles.** In a large photo (a side longer than 960 pixels), small organisms become
   only a few pixels wide once the photo is shrunk. The photo is therefore also cut into
   overlapping 640-pixel tiles, and each tile is searched at full resolution. This is what
   makes drawers with hundreds of specimens work. Tiles are skipped when the whole photo
   shows only large organisms (each confident one at least 30% of the photo's longer
   side), as in a photo of one specimen. They still run when an organism fills nearly the
   whole photo (80% of its longer side or more), since several large organisms side by
   side may then have been seen as one.
4. **Refinement.** Each organism kept by `filter` is then searched again in a close-up window around it,
   where it fills more of the network's input, so legs, antennae and wing edges come out
   sharper. The new outline is used only if it agrees with the first one, and it may not
   grow into a neighbour.
5. **Clean-up.** The same organism found twice (in the whole photo and in a tile, say) is
   kept once; a piece of an organism found on its own is dropped; specks smaller than
   16 pixels are dropped. Each pixel is given to at most one organism, the most confident,
   so with a replaced background neighbours never appear in each other's crops.
6. **Threshold.** `photo.candidates` keeps everything scoring at least 0.1;
   `candidates.filter(threshold)` keeps the organisms scoring at least `threshold` (0.5
   by default). Lower it to find more organisms at the cost of more false ones.
7. **Cropping.** Each organism's crop is a square around its box, enlarged by `padding`
   times its longer side on every side. With the background kept, the square stays inside
   the photo (it shifts near the edges). With a replaced background the margin is exact
   and anything outside the photo is filled with the background. The mask's soft edge is
   used as transparency, so outlines are smooth rather than jagged.

All of this runs on [ONNX Runtime](https://onnxruntime.ai/), on the CPU by default. There
is no PyTorch or other heavy dependency.

## The model

The network is an [RF-DETR](https://github.com/roboflow/rf-detr) segmentation model, the
smallest size ("Nano"), fine-tuned to find a single class: organism. It is published on
the [Hugging Face Hub](https://huggingface.co/Jont1s/bugcrop-models), and `bugcrop`
downloads a fixed version of it and checks its checksum, so a given version of the
library always runs the same weights.

It was trained on public photos from [GBIF](https://www.gbif.org/) (iNaturalist
observations, museum and lab photos), [Wikimedia Commons](https://commons.wikimedia.org/)
(collection drawers, light traps) and a public dataset of sticky traps, under CC0, CC BY
and CC BY-NC licenses. The training masks were produced by a much larger model,
[SAM 3](https://huggingface.co/facebook/sam3), and filtered by rules tuned against
hand-checked examples. Photos of plants, fungi and herbarium sheets were included as
examples of what is *not* an organism.

Because part of the training photos are licensed for non-commercial use only, the model
weights are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## How well it does

The model was evaluated on 233 public photos never used in training, whose expected
organisms were checked by hand. Organisms touching the edge of a photo are left out of the
numbers below (they are still found and cropped).

| Kind of photo | Photos | Organisms | Mask AP | Found (recall) | Correct (precision) |
|---|---:|---:|---:|---:|---:|
| Lab photos, plain background | 40 | 36 | 92 | 97% | 92% |
| Collection drawers | 33 | 383 | 85 | 97% | 94% |
| Field photos | 39 | 33 | 80 | 97% | 87% |
| Pinned specimens | 38 | 113 | 67 | 93% | 95% |
| Crustaceans, millipedes, snails, worms, larvae | 34 | 35 | 53 | 66% | 62% |
| Sticky traps | 10 | 6 | 5 | 0% | 0% |
| **All** | **233** | **607** | **78** | **93%** | **91%** |

- **Found (recall)**: the share of real organisms that were cropped.
- **Correct (precision)**: the share of crops that really are an organism.
- **Mask AP**: how closely the outlines match the expected ones, from 0 to 100, averaged
  over strict and loose definitions of "matching". 100 would be perfect outlines; above
  80, outlines follow legs and antennae closely.

On 39 photos with no organism at all (plants, fungi, herbarium sheets), the model found
about one false organism for every eight photos.

**Speed**: about one second per photo on a laptop CPU (Apple M4), and a few seconds for
large drawer photos with many specimens.

## Known limitations

- **Sticky traps** with many tiny insects are not handled yet: most insects are missed.
- **Groups other than insects and spiders** (crustaceans, millipedes, snails, worms,
  larvae) are found less reliably, and some false organisms appear.
- **Pinned specimens**: outlines are rougher than in lab photos, and the head of the pin
  sometimes stays attached to the organism.
- **Touching organisms** may be merged into one crop or split unevenly.
- The score is the model's own confidence, not a calibrated probability: a score of 0.7
  does not mean a 70% chance of being right.

If `bugcrop` gets your photos wrong, a
[wrong detection report](https://github.com/JonatasCortes/bugcrop/issues/new?template=detection_report.yml)
with a sample image you are allowed to share helps improve the next model.
