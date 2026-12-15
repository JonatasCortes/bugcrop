import subprocess
import sys

import bugcrop


def test_version_is_exposed() -> None:
    assert isinstance(bugcrop.__version__, str)
    assert bugcrop.__version__


def test_public_api_is_explicit() -> None:
    assert "__version__" in bugcrop.__all__
    for name in bugcrop.__all__:
        assert hasattr(bugcrop, name), name


def test_import_does_not_load_heavy_runtime() -> None:
    # The inference runtime must only be imported when a Cropper is created,
    # so that `import bugcrop` stays fast.
    code = "import sys, bugcrop; sys.exit('onnxruntime' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], check=False)
    assert result.returncode == 0
