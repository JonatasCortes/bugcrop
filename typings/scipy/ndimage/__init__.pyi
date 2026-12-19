"""Minimal local stub: only what the training package uses."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

def binary_fill_holes(input: NDArray[np.bool_], structure: Any = ...) -> NDArray[np.bool_]: ...
def label(input: NDArray[np.bool_], structure: Any = ...) -> tuple[NDArray[np.int32], int]: ...
