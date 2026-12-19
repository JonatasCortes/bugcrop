"""Shared fixtures: a stand-in for the real model, so tests never download it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from bugcrop import _cropper

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

QUERIES, GRID = 4, 78


def constant_model(path: Path) -> Path:
    """Write a model whose one query is a square over the middle 40% of any input."""
    dets = np.zeros((1, QUERIES, 4), np.float32)
    dets[0, 0] = [0.5, 0.5, 0.4, 0.4]
    labels = np.full((1, QUERIES, 2), -9.0, np.float32)
    labels[0, 0, 0] = 3.0  # score 0.95
    masks = np.full((1, QUERIES, GRID, GRID), -9.0, np.float32)
    masks[0, 0, 24:54, 24:54] = 9.0
    outputs: dict[str, NDArray[np.float32]] = {"dets": dets, "labels": labels, "masks": masks}
    nodes = [
        helper.make_node("Constant", [], [name], value=numpy_helper.from_array(array, name))
        for name, array in outputs.items()
    ]
    graph = helper.make_graph(
        nodes,
        "constant",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 312, 312])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, list(array.shape))
            for name, array in outputs.items()
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


@pytest.fixture
def fake_model(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every Cropper load ``constant_model`` and cache nothing in the user's folders."""
    model = constant_model(tmp_path_factory.mktemp("model") / "constant.onnx")

    def ensure_model(_info: object) -> Path:
        return model

    monkeypatch.setattr(_cropper, "ensure_model", ensure_model)
    monkeypatch.setenv("BUGCROP_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))


def _photo(path: Path, size: tuple[int, int] = (200, 100), **options: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (30, 120, 30)).save(path, **options)
    return path


@pytest.fixture
def photo() -> Callable[..., Path]:
    """Return a function that writes a plain image (one organism for the constant model)."""
    return _photo
