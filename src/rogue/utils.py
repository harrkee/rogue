"""Some typehinting shorthands."""

from typing import TypeAlias

import numpy as np
import numpy.typing as npt

NumArray: TypeAlias = npt.NDArray[np.floating | np.signedinteger]
FloatArray: TypeAlias = npt.NDArray[np.floating]
IntArray: TypeAlias = npt.NDArray[np.signedinteger]
TimeArray: TypeAlias = npt.NDArray[np.floating | np.signedinteger | np.datetime64]
