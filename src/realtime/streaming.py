"""Fase 2 — Featureização em janela deslizante e detector ao vivo.

O IDS ao vivo mantém, por CAN ID, um buffer dos frames recebidos na última
janela de W segundos (deslizante). A cada `stride` segundos, fecha uma
avaliação: computa as MESMAS 6 features universais da Fase 1 para cada ID
ativo na janela e aplica o detector híbrido carregado do artefato.

Janela deslizante (W=1 s, stride=0,1 s) em vez de tumbling: a largura de 1 s
mantém a semântica das features idêntica à do treino (estatísticas sobre 1 s),
mas o passo de 0,1 s dá resolução de latência ~100 ms — a latência de
detecção só é mensurável em streaming (métrica exclusiva da Fase 2, seção 4
do CONTEXTO_PROJETO.md). Decisão registrada em docs/05.

Detector híbrido (D22, docs/04): alerta por ID se
  (a) ID desconhecido no perfil, OU
  (b) RF_proba > theta_rf, OU
  (c) score_baseline (max |z|) > theta_baseline  [rede de segurança p/
      ataques de tipo não visto].
"""

import threading
from collections import defaultdict, deque

import numpy as np

_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None],
                          axis=1).sum(axis=1).astype(np.uint8)


def _entropy_bits(values: list[int]) -> float:
    if not values:
        return np.nan
    counts = np.bincount(np.asarray(values, dtype=np.uint8), minlength=256)
    n = counts.sum()
    nz = counts[counts > 0]
    return float(np.log2(n) - (nz * np.log2(nz)).sum() / n)


def window_features_for_id(frames: list, window_s: float) -> dict:
    """Computa as 6 features de um ID a partir da lista de frames
    (t_mono, payload_hex, dlc) na janela. Espelha src/features/extract.py.
    """
    n = len(frames)
    ts = [f[0] for f in frames]
    payloads = [f[1] for f in frames]
    dlcs = [f[2] for f in frames]

    iats = np.diff(ts) if n >= 2 else np.array([])
    byte_vals = []
    for p in payloads:
        byte_vals.extend(int(p[i:i + 2], 16) for i in range(0, len(p), 2))

    # dinâmica de payload entre frames consecutivos de mesmo tamanho
    hams, changed = [], set()
    max_bytes = max((d for d in dlcs), default=0)
    for a, b in zip(payloads[:-1], payloads[1:]):
        if len(a) != len(b) or not a:
            continue
        ba = bytes.fromhex(a)
        bb = bytes.fromhex(b)
        xor = np.frombuffer(ba, np.uint8) ^ np.frombuffer(bb, np.uint8)
        hams.append(int(_POPCOUNT[xor].sum()))
        changed.update(np.nonzero(xor)[0].tolist())

    return {
        "freq_hz": n / window_s,
        "mean_iat": float(np.mean(iats)) if iats.size else np.nan,
        "min_iat": float(np.min(iats)) if iats.size else np.nan,
        "payload_entropy_bits": _entropy_bits(byte_vals),
        "mean_ham_bits": float(np.mean(hams)) if hams else np.nan,
        "frac_changing_bytes": (len(changed) / max_bytes
                                if hams and max_bytes else np.nan),
    }


class LiveDetector:
    """Carrega o artefato da Fase 1 e pontua um vetor de features por ID."""

    def __init__(self, artifact: dict, theta_rf_key="q0.999",
                 theta_baseline_key="q0.999"):
        self.profile = artifact["profile"]
        self.rf = artifact["rf"]
        self.features = artifact["features"]
        self.zcols = artifact["zcols"]
        self.theta_rf = artifact["theta_rf"][theta_rf_key]
        self.theta_baseline = artifact["theta_baseline"][theta_baseline_key]
        self._known = set(self.profile.index)
        self._med = {f: self.profile[f"{f}_med"].to_dict() for f in self.features}
        self._mad = {f: self.profile[f"{f}_mad"].to_dict() for f in self.features}

    def zvector(self, arb_id: int, feats: dict):
        z = np.zeros(len(self.features))
        zmax = 0.0
        for i, f in enumerate(self.features):
            x = feats[f]
            if x is None or (isinstance(x, float) and np.isnan(x)):
                continue
            zi = (x - self._med[f][arb_id]) / self._mad[f][arb_id]
            z[i] = zi
            zmax = max(zmax, abs(zi))
        return z, zmax

    def decide(self, arb_id: int, feats: dict) -> dict:
        """Retorna dict com is_alert, reason e scores para um ID na janela."""
        if arb_id not in self._known:
            return {"is_alert": True, "reason": "unknown_id",
                    "rf_proba": None, "baseline_score": float("inf")}
        z, zmax = self.zvector(arb_id, feats)
        proba = float(self.rf.predict_proba(z.reshape(1, -1))[0, 1])
        alert_rf = proba > self.theta_rf
        alert_bl = zmax > self.theta_baseline
        reason = ("rf" if alert_rf else "") + ("+baseline" if alert_bl else "")
        return {"is_alert": alert_rf or alert_bl,
                "reason": reason.strip("+") or "none",
                "rf_proba": proba, "baseline_score": zmax}

    def decide_batch(self, items: list) -> list:
        """Versão vetorizada de decide para uma lista de (arb_id, feats):
        uma única chamada rf.predict_proba para todos os IDs conhecidos. É o
        caminho usado ao vivo (evita ~N chamadas de RF por avaliação, que
        não acompanham o barramento em tempo real). Preserva a regra de ID
        desconhecido."""
        out = [None] * len(items)
        zrows, zmaxes, known_pos = [], [], []
        for i, (arb_id, feats) in enumerate(items):
            if arb_id not in self._known:
                out[i] = {"is_alert": True, "reason": "unknown_id",
                          "rf_proba": None, "baseline_score": float("inf")}
                continue
            z, zmax = self.zvector(arb_id, feats)
            zrows.append(z)
            zmaxes.append(zmax)
            known_pos.append(i)
        if known_pos:
            probas = self.rf.predict_proba(np.vstack(zrows))[:, 1]
            for k, i in enumerate(known_pos):
                proba = float(probas[k])
                zmax = zmaxes[k]
                a_rf = proba > self.theta_rf
                a_bl = zmax > self.theta_baseline
                reason = ("rf" if a_rf else "") + ("+baseline" if a_bl else "")
                out[i] = {"is_alert": a_rf or a_bl,
                          "reason": reason.strip("+") or "none",
                          "rf_proba": proba, "baseline_score": zmax}
        return out


class SlidingWindowIDS:
    """Mantém buffers por ID e emite avaliações a cada `stride` segundos."""

    def __init__(self, detector: LiveDetector, window_s=1.0, stride_s=0.1,
                 warmup_s=None):
        self.det = detector
        self.window_s = window_s
        self.stride_s = stride_s
        # Guard de warm-up: nenhuma avaliação antes que o buffer represente
        # uma janela cheia. Sem isso, as janelas parciais iniciais
        # subestimam freq_hz e geram falsos positivos (docs/05, 4.1).
        self.warmup_s = window_s if warmup_s is None else warmup_s
        self._buf = defaultdict(deque)   # arb_id -> deque[(t, payload, dlc)]
        self._next_eval = None
        self._t_start = None
        self._lock = threading.Lock()

    def _evict(self, now: float):
        lo = now - self.window_s
        for aid, dq in self._buf.items():
            while dq and dq[0][0] < lo:
                dq.popleft()

    def ingest(self, frame) -> None:
        """Caminho quente: apenas registra o frame (rápido, sob lock breve).
        Usado pela thread leitora ao vivo, para nunca bloquear o recv()
        durante a pontuação (evita descarte de frames — docs/05, 4.x)."""
        with self._lock:
            if self._t_start is None:
                self._t_start = frame.t_mono
                self._next_eval = frame.t_mono + self.warmup_s
            self._buf[frame.arb_id].append(
                (frame.t_mono, frame.payload, frame.dlc))

    def evaluate(self, now: float, collect: list = None) -> list:
        """Fecha uma avaliação em `now`: faz o snapshot dos buffers sob lock,
        e computa features/score FORA do lock. Retorna a lista de alertas.

        Se `collect` for uma lista, anexa (rf_proba, baseline_score) de TODOS
        os IDs conhecidos avaliados (usado para calibrar o limiar no regime
        de streaming a partir de tráfego benigno)."""
        if self._t_start is None or (now - self._t_start) < self.warmup_s:
            return []
        with self._lock:
            self._evict(now)
            snapshot = [(aid, list(dq)) for aid, dq in self._buf.items() if dq]
        items = [(aid, window_features_for_id(frames, self.window_s))
                 for aid, frames in snapshot]
        alerts = []
        for (aid, _f), dec in zip(items, self.det.decide_batch(items)):
            if collect is not None and dec["rf_proba"] is not None:
                collect.append((dec["rf_proba"], dec["baseline_score"]))
            if dec["is_alert"]:
                alerts.append({"t_mono": now, "arb_id": aid, **dec})
        return alerts

    def push(self, frame) -> list:
        """Caminho de thread única (offline): ingest + avalia quando vencido
        o passo. Mantém a semântica original para SimSource/testes."""
        self.ingest(frame)
        t = frame.t_mono
        if t >= self._next_eval and (t - self._t_start) >= self.warmup_s:
            self._next_eval = t + self.stride_s
            return self.evaluate(t)
        return []
