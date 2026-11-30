"""Shared data types for intermediate DIP pipeline stages."""

from dataclasses import dataclass

import numpy as np


@dataclass
class DIPStep:
    """Single intermediate Digital Image Processing stage."""

    key: str
    title: str
    lecture: str
    description: str
    image: np.ndarray
