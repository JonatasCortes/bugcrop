from __future__ import annotations

from pathlib import Path, PurePath

import numpy as np
import pytest
from PIL import Image

from bugcrop._sources import expand


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_folders_are_walked_in_path_order_skipping_hidden_and_other_files(tmp_path: Path) -> None:
    for name in ["b.png", "a/z.JPG", "a/b/c.tif", "c.webp", "notes.txt", ".hidden.png"]:
        touch(tmp_path / name)
    touch(tmp_path / ".cache" / "x.png")
    items = list(expand(tmp_path))
    assert [item.payload for item in items] == [
        tmp_path / "a/b/c.tif",
        tmp_path / "a/z.JPG",
        tmp_path / "b.png",
        tmp_path / "c.webp",
    ]
    folders = [PurePath("a/b"), PurePath("a"), PurePath(), PurePath()]
    assert [item.folder for item in items] == folders
    assert [item.index for item in items] == [0, 1, 2, 3]


def test_a_string_is_a_path_and_iterables_are_flattened(tmp_path: Path) -> None:
    image, pixels = Image.new("RGB", (2, 2)), np.zeros((2, 2, 3), np.uint8)
    touch(tmp_path / "dir" / "one.png")
    items = list(expand([str(tmp_path / "x.jpg"), image, tmp_path / "dir", pixels]))
    assert [type(item.payload) for item in items][1::2] == [Image.Image, np.ndarray]
    assert items[0].payload == tmp_path / "x.jpg"
    assert items[2].payload == tmp_path / "dir" / "one.png"
    assert [item.key for item in items] == [
        str(tmp_path / "x.jpg"),
        1,
        str(tmp_path / "dir" / "one.png"),
        3,
    ]


def test_wrong_types_are_reported_when_reached() -> None:
    with pytest.raises(TypeError, match="got int"):
        list(expand(3))
    stream = expand([Image.new("RGB", (2, 2)), [Image.new("RGB", (2, 2))]])
    next(stream)
    with pytest.raises(TypeError, match="got list"):
        next(stream)
