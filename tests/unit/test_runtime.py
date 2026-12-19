from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

from bugcrop import Device, GPUUnavailableError
from bugcrop._runtime import _conflicts, _session
from bugcrop._runtime._providers import (
    COREML,
    CPU,
    CUDA,
    DIRECTML,
    gpu_candidates,
    install_hint,
    provider_spec,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def identity(tmp_path: Path) -> Path:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = tmp_path / "identity.onnx"
    onnx.save(model, str(path))  # pyright: ignore[reportUnknownMemberType]
    return path


def test_cpu_session_runs(identity: Path, tmp_path: Path) -> None:
    for device in (Device.CPU, Device.AUTO):
        session = _session.create_session(identity, device, tmp_path)
        assert session.get_providers() == [CPU]
        x = np.array([[1, 2, 3]], dtype=np.float32)
        assert session.run(None, {"x": x})[0].tolist() == [[1, 2, 3]]


def test_gpu_without_accelerator_explains_how_to_get_one(
    identity: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CPU])
    with pytest.raises(GPUUnavailableError, match="no GPU support"):
        _session.create_session(identity, Device.GPU, tmp_path)


class FakeSession:
    """Stands in for InferenceSession: refuses CUDA, silently falls back from DirectML."""

    def __init__(self, path: str, options: Any, providers: list[Any]) -> None:
        name = providers[0] if isinstance(providers[0], str) else providers[0][0]
        if name == CUDA:
            raise RuntimeError("libcudnn.so.9: cannot open shared object file")
        self.providers = [name, CPU] if name == COREML else [CPU]

    def get_providers(self) -> list[str]:
        return self.providers


def test_gpu_tries_each_accelerator_and_rejects_a_silent_fallback(
    identity: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CUDA, DIRECTML, CPU])
    with pytest.raises(GPUUnavailableError) as error:
        _session.create_session(identity, Device.GPU, tmp_path)
    assert "libcudnn" in str(error.value)
    assert "not usable" in str(error.value)
    monkeypatch.setattr(ort, "get_available_providers", lambda: [CUDA, COREML, CPU])
    session = _session.create_session(identity, Device.GPU, tmp_path)
    assert session.get_providers()[0] == COREML


def test_gpu_order_and_options(tmp_path: Path) -> None:
    assert gpu_candidates([CPU, DIRECTML, COREML, CUDA]) == [CUDA, COREML, DIRECTML]
    assert gpu_candidates([CPU]) == []
    spec = provider_spec(COREML, tmp_path)
    assert isinstance(spec, tuple)
    assert spec[0] == COREML
    assert spec[1]["ModelCacheDirectory"] == str(tmp_path / "coreml")
    assert provider_spec(CUDA, tmp_path) == CUDA


@pytest.mark.parametrize(
    ("system", "machine", "nvidia", "expected"),
    [
        ("Linux", "x86_64", True, "onnxruntime-gpu[cuda,cudnn]"),
        ("Windows", "AMD64", True, "onnxruntime-gpu[cuda,cudnn]"),
        ("Windows", "AMD64", False, "onnxruntime-directml"),
        ("Darwin", "arm64", False, "--force-reinstall onnxruntime"),
        ("Darwin", "x86_64", False, "Device.CPU"),
        ("Linux", "x86_64", False, "MIGraphX"),
    ],
)
def test_install_hint_per_machine(system: str, machine: str, nvidia: bool, expected: str) -> None:
    assert expected in install_hint(system, machine, nvidia)
    assert install_hint()  # this machine


def test_conflicting_runtimes_warn() -> None:
    with pytest.warns(RuntimeWarning, match=r"pip uninstall -y onnxruntime onnxruntime-gpu"):
        _conflicts.warn_if_conflicting(["onnxruntime", "onnxruntime-gpu"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _conflicts.warn_if_conflicting(["onnxruntime"])
    assert "onnxruntime" in _conflicts.installed_runtimes()
