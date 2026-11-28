"""Etapa 03 — Baseline estatístico de detecção "cega" por (janela, ID).

Modelo de normalidade: para cada CAN ID observado no tráfego benigno de
calibração, o perfil guarda mediana e MAD (Median Absolute Deviation,
escalada por 1,4826 para consistência com o desvio-padrão sob normalidade;
Rousseeuw & Croux, 1993) de cada feature universal. Estimadores robustos
evitam que janelas atípicas do próprio tráfego benigno inflem o perfil.

Scoring (cego — sem qualquer uso de injection_id/rótulos):
    z_f = (x_f - mediana_f) / MAD*_f   por feature f disponível
    score = max_f |z_f|                (desvio BILATERAL)
O desvio bilateral é deliberado: a Etapa 02 (docs/02, 4.4) mostrou que o
ataque reverse_light_off REDUZ a entropia do payload — um detector
unilateral "desvio alto = anomalia" inverte esse caso (AUC ~0,02 observada
no Argos-Car; CONTEXTO_PROJETO.md seção 5).

Variante com direção (Etapa 11/E1, D43): `direction="freq_upper"` torna a
frequência UNILATERAL (só aumento conta: max(z_freq, 0)) e mantém |z| nas
demais features. Motivo: injeção só ACRESCENTA quadros ao ID atacado; a queda
de frequência de IDs benignos durante o ataque (contenção ou perda de
registro, docs/11 C1) era a origem de quase toda a FP_other do escore
bilateral. É também a convenção de Young et al. (2019). `"rate_upper"`
estende a mesma lógica aos intervalos (frequência só para cima, mean_iat e
min_iat só para baixo) e serve como análise de sensibilidade. Custo
assumido: ataques de supressão (ID que some ou rareia) deixam de ser vistos
pela frequência.

Regra de ID desconhecido: (janela, ID) cujo ID não existe no perfil recebe
score = +inf (alerta imediato). Justificativa: em CAN, o conjunto de IDs de
um veículo é fixo por construção (DBC); um ID nunca visto é, por si só,
anômalo (cf. fuzzing no ROAD/HCRL injetando IDs inexistentes).

MAD nulo (feature constante no benigno) recebe piso MAD_FLOOR: qualquer
desvio de uma feature historicamente constante gera |z| grande — é o
comportamento desejado, com estabilidade numérica.

Rótulos NUNCA entram no perfil nem no score; são usados apenas na avaliação
(evaluate.py).
"""

import numpy as np
import pandas as pd

# features universais usadas no score (docs/03, decisão D13)
SCORE_FEATURES = ["freq_hz", "mean_iat", "min_iat", "payload_entropy_bits"]
# conjunto estendido com dinâmica de payload (Etapa 04, P9 — docs/04)
EXTENDED_FEATURES = SCORE_FEATURES + ["mean_ham_bits", "frac_changing_bytes"]

# sentido do desvio que conta como anomalia, por feature:
# +1 = só aumento, -1 = só queda; features ausentes do dict = bilateral
DIRECTIONS = {
    "bilateral": {},
    "freq_upper": {"freq_hz": +1},
    "rate_upper": {"freq_hz": +1, "mean_iat": -1, "min_iat": -1},
}

MAD_CONSISTENCY = 1.4826
MAD_FLOOR = 1e-6


def build_profile(frames: list[pd.DataFrame],
                  features: list[str] = SCORE_FEATURES) -> pd.DataFrame:
    """Constrói o perfil por ID a partir de features de tráfego benigno.

    `frames`: lista de DataFrames por (janela, ID) — saída da Etapa 02.
    Retorna DataFrame indexado por arb_id com colunas <f>_med, <f>_mad e
    n_windows.
    """
    df = pd.concat(frames, ignore_index=True)
    if (df["label_attack"] != 0).any() or df["label_unknown"].any():
        raise ValueError("perfil deve ser construído apenas com tráfego benigno")
    g = df.groupby("arb_id")
    prof = pd.DataFrame({"n_windows": g.size()})
    for f in features:
        med = g[f].median()
        mad = (df[f] - med.reindex(df["arb_id"]).to_numpy()).abs() \
            .groupby(df["arb_id"]).median() * MAD_CONSISTENCY
        prof[f"{f}_med"] = med
        prof[f"{f}_mad"] = mad.clip(lower=MAD_FLOOR)
    return prof


def directional(z: np.ndarray, sign: int) -> np.ndarray:
    """Desvio que conta como anomalia: |z| (sign 0), max(z,0) (+1) ou
    max(-z,0) (-1). NaN preservado."""
    if sign == 0:
        return np.abs(z)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(z), np.nan, np.maximum(sign * z, 0.0))


def max_deviation(zcols: dict[str, np.ndarray],
                  direction: str = "bilateral") -> np.ndarray:
    """max_f desvio_f sobre as features dadas (nome -> z), ignorando NaN;
    linha sem nenhuma feature disponível -> 0."""
    signs = DIRECTIONS[direction]
    zmat = np.vstack([directional(z, signs.get(f, 0))
                      for f, z in zcols.items()])
    with np.errstate(invalid="ignore"):
        smax = np.nanmax(zmat, axis=0)
    return np.where(np.isnan(smax), 0.0, smax)


def score(features: pd.DataFrame, profile: pd.DataFrame,
          feature_names: list[str] = SCORE_FEATURES,
          direction: str = "bilateral") -> pd.DataFrame:
    """Score cego por linha (janela, ID). Retorna cópia com colunas:
    score (float), unknown_id (bool) e z_<f> por feature (z sempre com
    sinal; `direction` só muda como o z vira escore)."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction desconhecida: {direction}")
    out = features.copy()
    known = out["arb_id"].isin(profile.index)
    zs = {}
    for f in feature_names:
        med = profile[f"{f}_med"].reindex(out["arb_id"]).to_numpy()
        mad = profile[f"{f}_mad"].reindex(out["arb_id"]).to_numpy()
        z = (out[f].to_numpy() - med) / mad
        out[f"z_{f}"] = z
        zs[f] = z
    # linha sem nenhuma feature disponível (todas NaN) -> sem evidência
    smax = max_deviation(zs, direction)
    out["score"] = np.where(known, smax, np.inf)
    out["unknown_id"] = ~known
    return out
