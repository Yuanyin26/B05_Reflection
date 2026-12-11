"""Read and validate a numeric matrix/vector JSON document without solving it."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .io import unique_object


Number = int | float


def require_number(value: object, location: str) -> None:
    if type(value) is int:
        return
    if type(value) is float and math.isfinite(value):
        return
    raise ValueError(f"{location} must be a finite JSON number, not a boolean or string")


@dataclass(frozen=True)
class MatrixInput:
    P: tuple[tuple[Number, ...], ...]
    v: tuple[Number, ...]

    @classmethod
    def from_json(cls, raw: str) -> MatrixInput:
        document = json.loads(raw.removeprefix("\ufeff"), object_pairs_hook=unique_object)
        if not isinstance(document, dict) or set(document) != {"P", "v"}:
            raise ValueError("Matrix input must contain exactly P and v")
        matrix, vector = document["P"], document["v"]
        if not isinstance(matrix, list) or not matrix:
            raise ValueError("P must be a non-empty matrix")
        if not isinstance(vector, list) or not vector:
            raise ValueError("v must be a non-empty vector")
        columns = len(vector)
        for row_index, row in enumerate(matrix):
            if not isinstance(row, list) or len(row) != columns:
                raise ValueError(f"P row {row_index} must contain exactly len(v)={columns} entries")
            for column_index, value in enumerate(row):
                require_number(value, f"P[{row_index}][{column_index}]")
        for index, value in enumerate(vector):
            require_number(value, f"v[{index}]")
        return cls(tuple(tuple(row) for row in matrix), tuple(vector))

    @classmethod
    def from_file(cls, path: str | Path) -> MatrixInput:
        return cls.from_json(Path(path).read_text(encoding="utf-8-sig"))

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.P), len(self.v)

    def summary(self) -> dict:
        rows, columns = self.shape
        return {
            "input_format": "matrix_input", "rows": rows, "columns": columns,
            "v_length": len(self.v), "matrix_entries": rows * columns,
            "numeric_values_validated": True,
        }
