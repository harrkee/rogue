from typing import TypeAlias

import numpy as np

NumArray1D: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64 | np.int64]]
FloatArray1D: TypeAlias = np.ndarray[tuple[int], np.dtype[np.float64]]
FloatArray2D: TypeAlias = np.ndarray[tuple[int, int], np.dtype[np.float64]]
IntArray1D: TypeAlias = np.ndarray[tuple[int], np.dtype[np.int64]]
TimeArray1D: TypeAlias = np.ndarray[
    tuple[int], np.dtype[np.float64 | np.int64 | np.datetime64]
]
