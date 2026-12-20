"""What `Model.detect` gives back: a `Photo`, its `Candidates` and each `Organism`.

A photo's candidates are everything the model saw that may be an organism, most confident
first, as the model first drew them. `Candidates.filter` keeps the ones worth keeping and
refines them (a second, closer look at each), which is why refining costs nothing for the
candidates nobody keeps. Refined organisms are remembered, so filtering again is cheap.
`Organism.crop` and `Candidates.crop` cut pictures out of the photo (see `_crop`).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast, final, overload

from bugcrop._crop import Crop, make_crop
from bugcrop._detector import settle
from bugcrop._stream import Stream

if TYPE_CHECKING:
    from pathlib import Path, PurePath

    import numpy as np
    from numpy.typing import NDArray
    from PIL import Image

    from bugcrop._background import Background
    from bugcrop._detector import Detection, Detector
    from bugcrop._geometry import BBox
    from bugcrop._imageio import Loaded, Meta
    from bugcrop._sources import Item

__all__ = ["Candidates", "Organism", "Photo", "PhotoStream", "make_photo"]

PADDING = 0.1  # margin around the organisms by default, as a share of the longer side


@final
class Organism:
    """One organism, or what may be one: a candidate of a `Photo`.

    Attributes
    ----------
    index
        Its rank among the photo's candidates: 1 for the most confident. It stays the same
        after filtering, so it names the organism in a photo.
    score
        The model's confidence that it is an organism, between 0 and 1.
    bbox
        Its tight box in the photo, in pixels.
    """

    __slots__ = ("_detection", "_shared", "bbox", "index", "score")

    def __init__(self, index: int, detection: Detection, shared: _Shared) -> None:
        self.index = index
        self.score = detection.score
        self.bbox: BBox = detection.box
        self._detection = detection
        self._shared = shared

    @property
    def mask(self) -> NDArray[np.bool_]:
        """The pixels that belong to the organism, over its `bbox` (``height x width``)."""
        return self._detection.mask

    def crop(
        self,
        padding: float = PADDING,
        background: Background | str = "keep",
        square: bool = True,
    ) -> Crop:
        """Cut this organism out of the photo.

        Organisms given by `Candidates.filter` are refined; candidates taken straight from
        ``photo.candidates`` are not, so filter first for the sharpest outlines.

        Parameters
        ----------
        padding
            The margin around the organism, as a fraction of its longer side (0.1 adds 10%
            on each side); ``>= 0``.
        background
            What surrounds the organism: ``"keep"`` (the photo itself), ``"transparent"``,
            ``"white"``, ``"black"``, a color as ``"#RRGGBB"`` or ``"R,G,B"``, or a
            `Background`. Anything but ``"keep"`` leaves only this organism.
        square
            Whether the crop is square; otherwise it follows the organism's shape.

        Raises
        ------
        TypeError, ValueError
            For an option of the wrong type or out of range.
        """
        shared = self._shared
        return make_crop(
            shared.image,
            shared.meta,
            [self._detection.soft],
            padding=padding,
            background=background,
            square=square,
        )

    def __repr__(self) -> str:
        return f"Organism(index={self.index}, score={self.score:.3f}, bbox={self.bbox!r})"


class _Shared:
    """What a photo's organisms share: the image, the candidates as found, refined ones."""

    def __init__(
        self, image: Image.Image, meta: Meta, detector: Detector, found: list[Detection]
    ) -> None:
        self.image = image
        self.meta = meta
        self.detector = detector
        self.found = dict(enumerate(found, 1))
        self.done: dict[int, Detection] = {}
        self.lock = threading.Lock()

    def refined(self, index: int) -> Detection:
        """Return the candidate ranked ``index``, refined (only the first time)."""
        with self.lock:
            if index not in self.done:
                self.done[index] = self.detector.refine(self.image, self.found[index])
            return self.done[index]


@final
class Candidates(Sequence[Organism]):
    """Organisms of a photo, most confident first.

    Works like a tuple: ``len(candidates)``, ``candidates[0]`` (the most confident),
    ``for organism in candidates``. A slice is `Candidates` too. ``photo.candidates`` holds
    everything that scored at least 0.1, as the model first saw it; `filter` keeps the
    organisms worth keeping and refines them.
    """

    __slots__ = ("_found", "_organisms", "_shared")

    def __init__(self, found: Sequence[tuple[int, Detection]], shared: _Shared) -> None:
        self._found = tuple(found)
        self._organisms = tuple(Organism(index, d, shared) for index, d in self._found)
        self._shared = shared

    def __len__(self) -> int:
        return len(self._organisms)

    @overload
    def __getitem__(self, index: int) -> Organism: ...
    @overload
    def __getitem__(self, index: slice) -> Candidates: ...
    def __getitem__(self, index: int | slice) -> Organism | Candidates:
        if isinstance(index, slice):
            return Candidates(self._found[index], self._shared)
        return self._organisms[index]

    def filter(self, threshold: float = 0.5, *, keep_best: bool = False) -> Candidates:
        """Keep the organisms scoring at least ``threshold``, refined.

        Each kept organism is segmented again, more closely; then duplicates and parts of
        another organism are dropped and every pixel goes to the most confident organism
        covering it. Scores and indexes do not change.

        Parameters
        ----------
        threshold
            The lowest score kept, between 0 and 1. Candidates below 0.1 do not exist, so a
            lower threshold keeps the same as 0.1.
        keep_best
            Also keep the most confident candidate when it scores below ``threshold``, so
            that a photo known to hold an organism always gives one (if the model saw
            anything at all).

        Raises
        ------
        TypeError, ValueError
            For a threshold that is not a number between 0 and 1, or a ``keep_best`` that is
            not a bool.
        """
        if isinstance(threshold, bool) or not isinstance(cast("object", threshold), int | float):
            raise TypeError(f"threshold must be a number, got {type(threshold).__name__}")
        if not (math.isfinite(threshold) and 0 <= threshold <= 1):
            raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
        if not isinstance(cast("object", keep_best), bool):
            raise TypeError(f"keep_best must be True or False, got {type(keep_best).__name__}")
        chosen = [o for o in self._organisms if o.score >= threshold]
        if keep_best and self._organisms and not chosen:
            chosen = [self._organisms[0]]
        pairs = settle([(o.index, self._shared.refined(o.index)) for o in chosen])
        return Candidates(pairs, self._shared)

    def crop(
        self,
        padding: float = PADDING,
        background: Background | str = "keep",
        square: bool = True,
    ) -> Crop:
        """Cut one picture holding all these organisms out of the photo.

        Options as in `Organism.crop`; with a replaced background, all these organisms stay
        and everything else goes.

        Raises
        ------
        ValueError
            If there are no organisms, or for an option out of range.
        TypeError
            For an option of the wrong type.
        """
        shared = self._shared
        return make_crop(
            shared.image,
            shared.meta,
            [d.soft for _, d in self._found],
            padding=padding,
            background=background,
            square=square,
        )

    def __repr__(self) -> str:
        scores = ", ".join(f"{o.score:.2f}" for o in self._organisms[:5])
        more = ", ..." if len(self._organisms) > 5 else ""
        return f"Candidates({len(self._organisms)} with scores [{scores}{more}])"


@final
class Photo:
    """One image and the candidates the model found in it.

    Attributes
    ----------
    path
        The image file, or None for an image given in memory.
    relative_path
        Its path below the folder it was found in (just its name for a file given directly),
        handy to mirror the folder's layout; None for an image in memory.
    index
        Its position in the input of `Model.detect_many`, counting images that failed.
    image
        The image, upright (as its EXIF orientation says) and in RGB.
    size
        Its ``(width, height)`` in pixels.
    candidates
        What the model found, most confident first; see `Candidates`.
    """

    __slots__ = ("candidates", "image", "index", "path", "relative_path", "size")

    def __init__(
        self,
        *,
        index: int,
        path: Path | None,
        relative_path: PurePath | None,
        image: Image.Image,
        candidates: Candidates,
    ) -> None:
        self.index = index
        self.path = path
        self.relative_path = relative_path
        self.image = image
        self.size: tuple[int, int] = image.size
        self.candidates = candidates

    def __repr__(self) -> str:
        where = str(self.path) if self.path is not None else f"<image {self.index}>"
        return f"Photo({where!r}, size={self.size}, candidates={len(self.candidates)})"


def make_photo(item: Item, loaded: Loaded, detector: Detector) -> Photo:
    """Run ``detector`` on one image of the input and wrap what it found."""
    found = detector.candidates(loaded.image)
    shared = _Shared(loaded.image, loaded.meta, detector, found)
    path = loaded.path
    return Photo(
        index=item.index,
        path=path,
        relative_path=item.folder / path.name if path is not None else None,
        image=loaded.image,
        candidates=Candidates(list(enumerate(found, 1)), shared),
    )


class PhotoStream(Stream["Photo"]):
    """The photos of `Model.detect_many`, in the order of the input.

    Images are read ahead in a few threads while the model works on the current one. Close
    the stream, or use it in a ``with`` block, when stopping before the end.

    Attributes
    ----------
    failures : list of (str or int, BaseException)
        With ``skip_errors=True``, the images that could not be read: their path, or their
        index in the input for images in memory, and the error.
    """
