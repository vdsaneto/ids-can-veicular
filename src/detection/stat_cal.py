"""Estatístico com calibração por feature (E4, D72).

O escore do baseline é max_f desvio_f, com desvio_f = |z_f| (ou a parte
positiva, conforme a direção). As features com MAD no piso (1e-6: frequência
de IDs estritamente periódicos, payload constante) dão z da ordem de 1e6 para
um desvio de 1 quadro ou 1 bit, e dominam a cauda benigna. O θ fica nessa
escala e um desvio de 100 MADs no intervalo entre quadros nunca o alcança.

Aqui cada desvio_f vira a sua posição na distribuição benigna da própria
feature (ECDF num benigno de referência), e o escore é o máximo dessas
posições. É um detector só-benigno: nenhum rótulo de ataque entra. Acima do
máximo da referência, a posição continua crescendo devagar
(1 + log1p(excesso relativo) / 1e3) para manter a ordem entre extremos.
"""

import numpy as np
import pandas as pd

from detection.baseline import DIRECTIONS, directional


class CalibratedMax:
    def __init__(self, ref: pd.DataFrame, feats: list[str], direction: str,
                 side: str = "right"):
        # side="right": posição = fração da referência <= d (regra original,
        # D73); side="left": fração < d (cauda superior estrita, como a
        # ECDF da fusão após a D81). Sensibilidade da PR (anexo, ponto 3).
        self.side = side
        signs = DIRECTIONS[direction]
        self.feats = feats
        self.signs = {f: signs.get(f, 0) for f in feats}
        keep = ~ref["unknown_id"].to_numpy() & ~ref["label_unknown"].to_numpy()
        self.ref = {}
        for f in feats:
            d = self._dev(ref.loc[keep], f)
            self.ref[f] = np.sort(d[~np.isnan(d)])

    def _dev(self, df: pd.DataFrame, f: str) -> np.ndarray:
        return directional(df[f"z_{f}"].to_numpy(dtype=float), self.signs[f])

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(df))
        for f in self.feats:
            r = self.ref[f]
            d = self._dev(df, f)
            nan = np.isnan(d)
            d = np.where(nan, -np.inf, d)
            p = np.searchsorted(r, d, side=self.side) / len(r)
            top = r[-1]
            over = d > top
            p[over] = 1.0 + np.log1p((d[over] - top)
                                     / (abs(top) + 1.0)) / 1e3
            p[nan] = 0.0
            out = np.maximum(out, p)
        return np.where(df["unknown_id"].to_numpy(), np.inf, out)
