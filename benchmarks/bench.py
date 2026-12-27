"""Subprocess adapter for invoking the `dart` JSON CLI from Python."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class DartCliAdapter:
    """Thin wrapper around the compiled `dart` binary JSON interface."""

    def __init__(self, binary_path: str | Path) -> None:
        self.binary_path = Path(binary_path).resolve()

    def _run_json(self, subcommand: str, payload: dict[str, Any]) -> dict[str, Any]:
        proc = subprocess.run(
            [str(self.binary_path), subcommand, "--json"],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def train(
        self,
        mode: str,
        patterns: list[list[float]] | list[list[int]],
        config: dict[str, Any],
        threads: int = 1,
        min_categories_per_shard: int = 16,
    ) -> dict[str, Any]:
        """Run `dart train --json` on the supplied patterns."""
        return self._run_json(
            "train",
            {
                "mode": mode,
                "config": config,
                "threads": threads,
                "min_categories_per_shard": min_categories_per_shard,
                "patterns": patterns,
            },
        )

    def predict(
        self,
        mode: str,
        patterns: list[list[float]] | list[list[int]],
        config: dict[str, Any],
        dim: int,
        categories: list[dict[str, Any]],
        threads: int = 1,
    ) -> dict[str, Any]:
        """Run `dart predict --json` against persisted categories."""
        return self._run_json(
            "predict",
            {
                "mode": mode,
                "config": config,
                "dim": dim,
                "categories": categories,
                "threads": threads,
                "patterns": patterns,
            },
        )
