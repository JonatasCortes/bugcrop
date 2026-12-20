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

This is all most users need: `bugcrop` runs on the CPU by default, on every machine.
To check the installation:

```bash
bugcrop --version
```

## The model download

The model is not part of the package: download it once, before the first use.

=== "Command line"

    ```bash
    bugcrop download nano
    ```

=== "Python"

    ```python
    import bugcrop

    bugcrop.download("nano")
    ```

The download (130 MB) shows its progress and its checksum is verified. Asking again does
nothing once the model is there, so a script can safely call `bugcrop.download("nano")`
every time it starts; `force=True` (or `--force`) downloads it again. Using the library
without the model raises `ModelNotFoundError`, whose message says how to download it.

The model is stored once per user, in:

| System | Folder |
|---|---|
| Windows | `%LOCALAPPDATA%\bugcrop\Cache` |
| macOS | `~/Library/Caches/bugcrop` |
| Linux | `$XDG_CACHE_HOME/bugcrop`, or `~/.cache/bugcrop` |

To store it elsewhere, see the [environment variables](usage.md#environment-variables).
Only the download uses the network. Several processes started at once (on a computing
cluster, for example) share a single download safely.

If the download fails, the error message gives the address of the file and the folder to
put it in, so you can download it by hand. Behind a proxy, set the usual `HTTPS_PROXY`
environment variable. On macOS with Python from python.org, a certificate error means
Python's certificates are not installed yet: run *Install Certificates.command* from the
Python folder in Applications.

## Model license

The code is under the Apache License 2.0. The model weights, downloaded separately from the
[Hugging Face Hub](https://huggingface.co/Jont1s/bugcrop-models), are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), because part of the
training data carries that license: they are intended for academic and other
non-commercial use.

## GPU acceleration

Pass `device=Device.GPU` (or `--device gpu`) to use an accelerator. On a laptop CPU the
model processes roughly one image per second, so a GPU mostly pays off for large
collections.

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

    Nothing to install: the default runtime already includes CoreML. On Apple Silicon
    laptops the CPU is usually as fast for this model, which is why it is the default.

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
