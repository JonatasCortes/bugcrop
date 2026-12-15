# Installation

`bugcrop` requires Python 3.11 or newer and runs on Windows, macOS and Linux.

=== "pip"

    ```bash
    pip install bugcrop
    ```

=== "uv"

    ```bash
    uv add bugcrop
    ```

This is all most users need. On Apple Silicon Macs the default installation already uses
the GPU and the Neural Engine. On other machines it runs on the CPU.

## Optional extras

| Extra | Adds | Install |
|---|---|---|
| `heic` | Reading `.heic` / `.heif` photos (iPhone) | `pip install "bugcrop[heic]"` |

## GPU acceleration

The inference runtime comes in separate packages for each kind of accelerator, and only one
of them can be installed at a time. To use a GPU on Windows or Linux, replace the default
runtime:

=== "NVIDIA (Windows, Linux)"

    ```bash
    pip uninstall -y onnxruntime
    pip install "onnxruntime-gpu[cuda,cudnn]"
    ```

=== "Any GPU on Windows (AMD, Intel, NVIDIA)"

    ```bash
    pip uninstall -y onnxruntime
    pip install onnxruntime-directml
    ```

=== "Apple Silicon (macOS)"

    Nothing to do: the default installation already includes GPU support.

!!! tip "Not sure what your machine supports?"
    If you request the GPU and no usable accelerator is found, `bugcrop` raises an error that
    contains the exact command for your machine.

!!! warning "Upgrading `bugcrop` after switching runtimes"
    `pip install -U bugcrop` may reinstall the CPU runtime next to the GPU one, and the two
    conflict. If that happens, `bugcrop` warns you and shows the command that fixes it.

### With uv

In a `uv` project you can swap the runtime declaratively, which avoids the conflict
entirely. Drop the default runtime with an override in your `pyproject.toml`:

```toml
[tool.uv]
override-dependencies = ["onnxruntime ; sys_platform == 'never'"]
```

and add the runtime you want:

```bash
uv add "onnxruntime-gpu[cuda,cudnn]"   # or: uv add onnxruntime-directml
```

## Intel Macs

Recent `onnxruntime` releases no longer ship wheels for Intel Macs. On those machines pip
falls back to the last release that supports them, and `bugcrop` runs on the CPU.
