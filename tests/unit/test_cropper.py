"""The whole pipeline, with an ONNX model that always finds one organism in the middle."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from bugcrop import (
    Background,
    BBox,
    Cropper,
    Device,
    ImageReadError,
    Result,
    _cropper,
)

if TYPE_CHECKING:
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


@pytest.fixture(autouse=True)
def fake_model(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    model = constant_model(tmp_path_factory.mktemp("model") / "constant.onnx")

    def ensure_model(_info: object) -> Path:
        return model

    monkeypatch.setattr(_cropper, "ensure_model", ensure_model)
    monkeypatch.setenv("BUGCROP_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))


def photo(path: Path, size: tuple[int, int] = (200, 100), **options: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (30, 120, 30)).save(path, **options)
    return path


def test_one_image_in_memory() -> None:
    result = Cropper(padding=0.0).process_one(Image.new("RGB", (200, 100)))
    assert result.source is None
    assert result.size == (200, 100)
    assert len(result.crops) == 1
    crop = result.crops[0]
    assert crop.index == 0
    assert crop.score == pytest.approx(0.9526, abs=1e-3)
    x0, y0, x1, y1 = crop.bbox  # the middle of the image, or of the refinement window
    assert abs((x0 + x1) / 2 - 100) <= 2
    assert abs((y0 + y1) / 2 - 50) <= 2
    assert 50 <= crop.bbox.width <= 80
    assert crop.region.width == crop.region.height  # square
    assert crop.image.size == (crop.region.width, crop.region.height)
    assert crop.mask.shape == (crop.region.height, crop.region.width)
    assert crop.mask.any()
    assert crop.image is crop.image  # made once
    assert "crops=1" in repr(result)
    assert "score=0.95" in repr(crop)


def test_saving_names_and_formats(tmp_path: Path) -> None:
    source = photo(tmp_path / "in" / "IMG_1.JPEG", quality=90)
    result = Cropper().process_one(str(source))
    assert result.source == str(source)
    out = tmp_path / "out"
    assert result.save(out) == out / "IMG_1.JPEG"
    assert result.save_crops(out) == [out / "IMG_1_00.JPEG"]
    assert result.crops[0].save(out, name="x", format="png") == out / "x_00.png"
    assert result.save(out, name="all", format="webp") == out / "all.webp"
    with Image.open(out / "IMG_1_00.JPEG") as written:
        assert written.format == "JPEG"
    in_memory = Cropper().process_one(np.zeros((50, 60, 3), np.uint8))
    assert in_memory.save(out) == out / "image_000000.png"
    assert in_memory.save_crops(out) == [out / "image_000000_00.png"]


def test_transparent_background(tmp_path: Path) -> None:
    cropper = Cropper(background=Background.TRANSPARENT, padding=0.5)
    result = cropper.process_one(photo(tmp_path / "a.jpg"))
    crop = result.crops[0]
    assert crop.image.mode == "RGBA"
    alpha = np.asarray(crop.image)[..., 3]
    assert alpha[0, 0] == 0
    assert alpha[alpha.shape[0] // 2, alpha.shape[1] // 2] == 255
    assert result.save_crops(tmp_path)[0].suffix == ".png"  # JPEG has no alpha
    with pytest.raises(ValueError, match="alpha"):
        crop.save(tmp_path, format="jpeg")


def test_nothing_found_copies_the_original(tmp_path: Path) -> None:
    source = photo(tmp_path / "in.jpg", quality=70)
    cropper = Cropper(threshold=0.99)
    result = cropper.process_one(source)
    assert result.crops == ()
    assert result.save_crops(tmp_path / "out") == []
    copied = result.save(tmp_path / "out")
    assert copied.read_bytes() == source.read_bytes()
    assert result.save(tmp_path) == source  # saving over itself leaves it alone
    assert source.read_bytes() == copied.read_bytes()
    converted = result.save(tmp_path / "out", format="png")
    with Image.open(converted) as written:
        assert written.format == "PNG"
    assert cropper.process_one(Image.new("RGB", (9, 9))).save(tmp_path).name == "image_000000.png"


def test_a_folder_keeps_order_and_mirrors_subfolders(tmp_path: Path) -> None:
    source = tmp_path / "photos"
    photo(source / "b.png")
    photo(source / "a" / "b.png")
    photo(source / "a" / "a.jpg")
    out = tmp_path / "out"
    with Cropper().process(source) as stream:
        results = list(stream)
    assert [r.index for r in results] == [0, 1, 2]
    names = [r.save_crops(out)[0].relative_to(out).as_posix() for r in results]
    assert names == ["a/a_00.jpg", "a/b_00.png", "b_00.png"]


def test_many_inputs_come_back_in_order() -> None:
    images = [Image.new("RGB", (100 + i, 80)) for i in range(12)]
    results = list(Cropper().process(images))
    assert [r.size[0] for r in results] == [100 + i for i in range(12)]
    assert [r.index for r in results] == list(range(12))


def test_unreadable_images(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    good = photo(tmp_path / "good.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"garbage")
    inputs: list[Path | Image.Image] = [bad, good, Image.new("RGB", (40, 40))]
    with pytest.raises(ImageReadError, match=r"bad\.png"):
        list(Cropper().process(inputs))
    stream = Cropper().process(inputs, skip_errors=True)
    with caplog.at_level(logging.WARNING, logger="bugcrop"):
        results = list(stream)
    assert [r.index for r in results] == [1, 2]
    assert [key for key, _ in stream.failures] == [str(bad)]
    assert isinstance(stream.failures[0][1], ImageReadError)
    assert "bad.png" in caplog.text


def test_closing_early_stops_the_stream() -> None:
    stream = Cropper().process(Image.new("RGB", (40, 40)) for _ in range(50))
    assert isinstance(next(stream), Result)
    stream.close()
    with pytest.raises(StopIteration):
        next(stream)


def test_one_cropper_serves_many_threads() -> None:
    cropper = Cropper()
    images = [Image.new("RGB", (120, 90)) for _ in range(8)]
    with ThreadPoolExecutor(4) as pool:
        boxes = [r.crops[0].bbox for r in pool.map(cropper.process_one, images)]
    assert len(set(boxes)) == 1
    assert isinstance(boxes[0], BBox)


def test_large_images_are_tiled() -> None:
    result = Cropper().process_one(Image.new("RGB", (1200, 900)))
    assert result.crops  # the tiles find their own middles; suppression keeps distinct ones
    assert [c.index for c in result.crops] == list(range(len(result.crops)))
    scores = [c.score for c in result.crops]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"padding": -0.1}, ValueError, "padding"),
        ({"padding": float("nan")}, ValueError, "finite"),
        ({"padding": "0.1"}, TypeError, "padding"),
        ({"padding": True}, TypeError, "padding"),
        ({"threshold": 1.0}, ValueError, "threshold"),
        ({"threshold": 0}, ValueError, "threshold"),
        ({"background": "white"}, TypeError, "Background"),
        ({"square": 1}, TypeError, "square"),
        ({"device": "tpu"}, ValueError, "tpu"),
        ({"device": 0}, TypeError, "Device"),
    ],
)
def test_invalid_arguments(options: dict[str, Any], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        Cropper(**options)


def test_wrong_inputs() -> None:
    cropper = Cropper(device=Device.CPU)
    with pytest.raises(TypeError, match="source"):
        cropper.process(3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="image"):
        cropper.process_one([Image.new("RGB", (4, 4))])  # type: ignore[arg-type]
    assert "padding=0.1" in repr(cropper)
