# bugcrop

**Find every insect (and other small invertebrate) in your photos and save each one as its
own image.**

![Two photos, a pinned bee and a caterpillar on a post, each followed by its crop with the background kept, replaced by white and made transparent](assets/example.jpg)

`bugcrop` is a Python library and a command-line tool for people who work with many photos
of small animals: natural history collections, field surveys, lab work. Give it a photo or
a folder of photos and it finds every organism, crops each one into its own image with a
margin you choose and, if you want, replaces the background with white, black, any colour
or transparency. It runs on an ordinary laptop, on Windows, macOS and Linux.

```bash
pip install bugcrop
bugcrop crop photos/ -o crops/
```

## Where to start

- **[Installation](installation.md)**: one `pip install`, plus optional GPU support.
- **[Command line](cli.md)**: crop a folder of photos without writing any code.
- **[Python usage](usage.md)**: use `bugcrop` from your own scripts and notebooks.
- **[How it works](how-it-works.md)**: what the model does, what it was trained on, and
  how well it does on each kind of photo.
- **[API reference](reference/api.md)**: every public class and function.

!!! note "Early release"
    This is version 0.x: the interface may still change between minor versions, and
    every change is listed in the [changelog](changelog.md).

## What counts as an organism

`bugcrop` has a single category, "organism", and never identifies species. It looks for
anything that looks like a "bug":

- **arthropods**: insects, spiders, scorpions, mites, harvestmen, centipedes, millipedes,
  woodlice, crabs, shrimps, crayfish;
- **gastropods**: slugs, snails and empty shells;
- **worms**: earthworms, leeches, flatworms;
- every life stage except eggs (larvae, caterpillars, nymphs, pupae, cocoons, adults),
  and moulted skins.

Pins, labels, scale bars and colour charts in collection photos are not part of the
organism: they disappear with the background when you replace it.

## Good to know

- The model is downloaded once, when you ask for it (`bugcrop download nano`, 68 MB);
  after that `bugcrop` works offline.
- It takes about one second per photo on a laptop CPU.
- It is most reliable on lab photos, field photos and collection drawers, and least
  reliable on sticky traps and on groups other than insects and spiders: see
  [how well it does](how-it-works.md#how-well-it-does).
- The code is free for any use (Apache 2.0); the model weights are for non-commercial use
  (CC BY-NC-SA 4.0).

## Citing bugcrop

If you use `bugcrop` in your research, please cite it, naming the version you used
(`bugcrop --version`) and the model (`nano`): each version runs a fixed version of the
model weights, so the two together say exactly what produced your crops. The metadata are
in [CITATION.cff](https://github.com/JonatasCortes/bugcrop/blob/main/CITATION.cff); GitHub's
"Cite this repository" button turns them into APA or BibTeX.

Every release is archived on Zenodo under the DOI
[10.5281/zenodo.25455726](https://doi.org/10.5281/zenodo.25455726), which covers all
versions. The Zenodo page also gives each version its own DOI: cite that one to name the
exact version you used.

Example photos: public domain (CC0), by BSW; A.R. Morphew and by kristinpiston, via
[GBIF](https://www.gbif.org/).
