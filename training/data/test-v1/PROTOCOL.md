# bugcrop test set v1

An independent set of about 300 public images for measuring bugcrop models. No model is
trained, tuned or chosen on it; it is used only for final measurements.

## Files

| File | What it holds |
|---|---|
| `candidates.jsonl` | Every image drawn, in the order used: the test images and, after them, ordered reserves for each part |
| `holdout.json` | The leakage groups of every candidate (reserves included) and the datasets reserved for testing. Training and validation images must belong to none of them |
| `replaced.json` | The reviewer's replacements under the rules below, with the reason for each |
| `images.jsonl` | Every candidate with its status (`test`, `reserve` or `rejected: <reason>`) and, for test images, file name, size, SHA-256 and difference hash |

The images themselves are not stored here: each row gives the URL it came from, its licence
and its author, and its SHA-256 identifies the exact file that was annotated.

## Composition

| Domain | Images | Sources |
|---|---|---|
| Pinned specimens | 45 | Museum insect specimens on GBIF, at most one image per museum dataset |
| Drawers and bulk samples | 35 | Wikimedia Commons "Insect collection cases", "Insect collection drawers", "Beetle collections" and "Riker mount"; once those ran out, "Lepidoptera collections", "Coleoptera collections", "Hemiptera collections" and "Insect collections in Japan". At most three per author |
| Field | 50 | iNaturalist insects and arachnids, at most one per observer |
| Traps | 40 | AMI-Traps light-trap camera images (18), PestNu yellow glue traps (10), UBC pitfall traps (12) |
| Lab | 40 | iBOL specimen photos, at most one per photo series (plate or project) |
| Other invertebrates | 50 | iNaturalist crustaceans, millipedes, centipedes, snails, worms and flatworms (35) and insect larvae (15), at most one per observer |
| Negatives | 40 | Herbarium sheets (20) and iNaturalist plants and fungi (20) |

GBIF images are drawn family by family (or museum by museum), visiting families in random
order and taking at most one image from each visit, so that no family dominates a domain.
Only CC0, CC BY and CC BY-NC images from GBIF, and openly licensed images and datasets from
Commons and Zenodo, are used.

## Independence

- **Leakage groups.** Images that share an iNaturalist observer, a museum dataset, an iBOL
  photo series (the catalogue number without its last part) or a Commons author are in
  one group. No test group contains any image used
  to train or develop bugcrop's first model, and `holdout.json` keeps future training data
  out of them.
- **Datasets reserved for testing.** AMI-Traps, the PestNu yellow glue traps and the UBC
  pitfall traps are used only here, so the trap scores measure traps no model has seen.
- **Copies.** An image that is the same photo as an earlier one (a bugcrop development
  image or a test image already taken), resized, recompressed or edited (cut out,
  captioned), is rejected. Two images
  count as the same photo when their difference hashes are within 6 of 64 bits, their
  width/height ratios within 2 %, and their 64 x 64 grey thumbnails differ by at most 2 (of
  255) per pixel on average. The last test matters on nearly uniform pictures (a white
  sheet, a yellow card), where difference hashes are noise: on the rejections of a first,
  hash-only run, copies differed by at most 0.8 and different photos by at least 4.6.
  Edited copies escape these tests and are rejected by the reviewer under rule 2.
- **Density cap.** In sources that count their organisms with human annotations (the three
  trap datasets), only images with at most 30 organisms are drawn, which keeps hand
  annotation feasible. Other sources are capped by the reviewer (rule 4 below): at 30
  organisms, except drawers and cases, capped at 60 because a drawer of 30 is a sparse
  one and their specimens are separate and quick to annotate. Dense traps and drawers are
  therefore under-represented; this is a stated limitation.

## Replacing an image

A test image is replaced by the next reserve of the same part only when:

1. it cannot be downloaded or decoded, or is smaller than 300 px on its short side;
2. it is a copy of an earlier image (see above);
3. it does not show the setting of its domain: for example a herbarium sheet among insect
   specimens (plant-pathology collections file some plant specimens under the insect that
   damaged them), a single specimen among drawers, a painting or landscape among traps.
   Images that belong to the setting stay even without an organism: label photos, empty
   trays and slides of an insect collection, empty traps;
4. it shows more than 30 target organisms, or more than 60 for drawers and cases (sources
   without counts; counted by eye, every organism in the picture, other drawers included).

An image is **never** replaced because it is hard, ambiguous or because a model fails on
it. Every replacement is recorded in `replaced.json` and `images.jsonl` with its reason.
When a part's reserves run out, further reserves come from a second draw from related
sources, listed in the composition table and used in their drawn order.

## What to annotate

One class, *organism*. The rule is taxonomic, so that it is objective:

- **Included:** all arthropods (insects, spiders, scorpions, mites, harvestmen, centipedes,
  millipedes, woodlice, crabs, shrimps, crayfish); gastropods, with or without the animal
  (slugs, snails, empty shells); annelids (earthworms, leeches); other macroscopic worms
  (flatworms); every life stage except eggs (larvae, caterpillars, nymphs, pupae, cocoons,
  adults); exuviae.
- **Excluded:** eggs and egg masses; isolated fragments (a loose wing or leg; an incomplete
  organism is still an organism); vertebrates, plants and fungi; pins, labels, scale bars
  and colour charts, which never enter a mask.

Every organism in the image gets its own mask, drawn by hand with click-assisted
segmentation and checked by eye: legs, antennae and wings are included; pins and labels are
not. Organisms cut by the image border are annotated as far as they are visible. Where the
annotator cannot decide whether something is an organism, it is marked *uncertain* and the
evaluation neither rewards nor penalises detections there.

No model proposes the objects: the annotator finds every organism. Where a dataset ships
human annotations (UBC pitfall masks, PestNu and AMI-Traps boxes), they may be loaded as a
starting point and are corrected to these rules.

All annotation is done by one person, the maintainer.
