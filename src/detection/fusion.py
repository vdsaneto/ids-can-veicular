"""Fusão por máximo de escores calibrados (regra da E1, D47; EC).

Cada componente (RF, estatístico) vira a sua posição na ECDF do próprio
escore num benigno de referência (o benigno de calibração do conjunto ou do
veículo novo); o escore fundido é o máximo das posições, com o mínimo como
desempate (peso 1e-6), e +inf quando algum componente dá +inf (regra de ID
desconhecido). O θ do sistema é um quantil do escore fundido no mesmo
benigno. Nenhum rótulo de ataque do conjunto avaliado entra.
"""

import numpy as np


class ECDF:
    """F(s) = fração do benigno de referência (finito) com escore < s.

    Estritamente abaixo (cauda superior, 1 − P(S_ben ≥ s)): um valor que
    empata no topo do benigno com massa k/n vale 1 − k/n, não 1. Com ≤
    (`side="right"`, regra da E1/E5) o máximo benigno de um componente
    discreto (stat4_uni no piso do MAD: 1 quadro = 1e6, ~3 % do benigno do
    HCRL) empata com qualquer escore acima de todo o benigno, e o θ do
    sistema cai no desempate (D81).
    """

    def __init__(self, ref: np.ndarray):
        ref = np.asarray(ref, dtype=float)
        self.ref = np.sort(ref[np.isfinite(ref)])
        if len(self.ref) == 0:
            raise ValueError("referência benigna vazia")

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.ref, s, side="left") / len(self.ref)


class MaxCalFusion:
    def __init__(self, *ref_scores: np.ndarray):
        if len(ref_scores) < 2:
            raise ValueError("a fusão precisa de pelo menos 2 componentes")
        self.ecdfs = [ECDF(r) for r in ref_scores]

    def __call__(self, *scores: np.ndarray) -> np.ndarray:
        if len(scores) != len(self.ecdfs):
            raise ValueError("número de componentes diferente da referência")
        p = [e(np.asarray(s, dtype=float))
             for e, s in zip(self.ecdfs, scores)]
        fused = np.maximum.reduce(p) + 1e-6 * np.minimum.reduce(p)
        inf = np.logical_or.reduce([np.isposinf(np.asarray(s, dtype=float))
                                    for s in scores])
        return np.where(inf, np.inf, fused)
