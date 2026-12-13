from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


class QuantileEncoder:
    def __init__(self, n_bins: int = 128):
        self.n_bins = n_bins
        self.edges: dict[str, np.ndarray] = {}

    @property
    def columns(self) -> list[str]:
        return list(self.edges)

    def fit(
        self, frame: pl.DataFrame, columns: list[str], sample_rows: int = 2_000_000, seed: int = 0
    ) -> 'QuantileEncoder':
        if frame.height > sample_rows:
            frame = frame.sample(sample_rows, seed=seed)
        q = np.linspace(0, 1, self.n_bins + 1)
        for c in columns:
            x = frame[c].cast(pl.Float64).drop_nulls().drop_nans().to_numpy()
            edges = np.quantile(x, q) if len(x) else np.zeros(self.n_bins + 1)
            self.edges[c] = edges.astype(np.float64)
        return self

    def fit_lazy(
        self, lf: pl.LazyFrame, columns: list[str], n_rows: int, sample_rows: int = 2_000_000
    ) -> 'QuantileEncoder':
        step = max(1, -(-n_rows // sample_rows))
        sample = lf.select(columns).gather_every(step).collect() if step > 1 else lf.select(columns).collect()
        return self.fit(sample, columns, sample_rows=max(sample_rows, sample.height))

    def transform_column(self, values: np.ndarray, column: str) -> np.ndarray:
        e = self.edges[column]
        x = np.nan_to_num(values.astype(np.float64), nan=0.0)
        idx = np.clip(np.searchsorted(e, x, side='right') - 1, 0, self.n_bins - 1)
        left, right = e[idx], e[idx + 1]
        width = right - left
        w = np.where(width > 0, (x - left) / np.where(width > 0, width, 1.0), 0.0)

        v = (idx + np.clip(w, 0.0, 1.0)) / self.n_bins
        return np.where(x >= e[-1], 1.0, np.where(x <= e[0], 0.0, v)).astype(np.float32)

    def transform(self, frame: pl.DataFrame, columns: list[str] | None = None) -> np.ndarray:
        cols = columns or self.columns
        out = np.empty((frame.height, len(cols)), np.float16)
        for j, c in enumerate(cols):
            out[:, j] = self.transform_column(frame[c].to_numpy(), c)
        return out

    def save(self, path: Path) -> None:
        np.savez(
            path, n_bins=self.n_bins, columns=np.array(self.columns), **{f'e_{c}': v for c, v in self.edges.items()}
        )

    @classmethod
    def load(cls, path: Path) -> 'QuantileEncoder':
        z = np.load(path)
        enc = cls(int(z['n_bins']))
        for c in z['columns']:
            enc.edges[str(c)] = z[f'e_{c}']
        return enc
