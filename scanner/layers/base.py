"""
Base layer interface that all detection layers implement.
"""

from __future__ import annotations

import abc
from pathlib import Path

from scanner.models import ClassifiedFile, Detection


class BaseLayer(abc.ABC):
    """Abstract base class for a detection layer."""

    layer_number: int = 0
    layer_name: str = "base"

    @abc.abstractmethod
    def scan(
        self,
        root_dir: Path,
        files: list[ClassifiedFile],
    ) -> list[Detection]:
        """
        Run this layer's scan over the given classified files.

        Args:
            root_dir: Absolute path to the codebase root.
            files: Pre-filtered list of files relevant to this layer.

        Returns:
            List of detections found.
        """
        ...
