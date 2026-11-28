# IDS para barramento CAN veicular sem conhecimento prévio do ID atacado

Código e resultados do Trabalho de Conclusão de Curso de Ciência da
Computação (Instituto de Computação, Universidade Federal Fluminense):

> Valter dos Santos Teixeira Neto. Orientador: Raphael Carlos Santos Machado.

O trabalho avalia detectores de intrusão para o barramento CAN que alertam
por par (janela, CAN ID) **sem saber de antemão qual ID está sob ataque**, e
mede, além de recall e taxa de falso positivo, a **FP_other**: a taxa de
falso positivo entre os demais IDs que trafegam durante a janela de ataque.
Os detectores (estatístico calibrado por feature, Random Forest, Isolation
Forest, SVM e a fusão por máximo de escores calibrados) são avaliados em
quatro conjuntos públicos, com transferência entre conjuntos, e validados ao
vivo sobre SocketCAN (`vcan0`).

## Conteúdo

```
src/
  preprocessing/   conversão dos quatro conjuntos para um esquema único
                   (Parquet) e diagnósticos dos dados
  features/        features comportamentais por (janela, ID), linhas de
                   ausência para IDs periódicos esperados
  detection/       detectores, calibração, fusão e avaliações
  attacks/         injetor de ataques sintéticos (fase ao vivo)
  realtime/        IDS em janela deslizante sobre SocketCAN
notebooks/         análises numeradas (scripts .py, não Jupyter)
  output/          resultados gerados (JSON) — todos os números do texto
scripts/           análises pontuais e geração das tabelas do artigo
figures/           scripts das figuras e as figuras geradas (PNG/PDF)
models/            detector treinado e limiar calibrado da fase ao vivo
resultados/
  tabelas_latex/   tabelas do artigo, geradas dos JSONs
  tabelas_md/      as mesmas tabelas em Markdown, para conferência
tests/             testes automatizados (pytest)
```

Os comentários do código citam decisões e etapas pelo código usado no
caderno de trabalho do projeto (por exemplo `D84`, `E3`, `docs/11`). Esse
caderno não faz parte deste repositório; os comentários foram mantidos como
estavam para que o código publicado seja o mesmo que gerou os resultados.

## Dados

Os conjuntos de dados não são redistribuídos aqui. Baixe-os das fontes
oficiais e extraia em `data/raw/`:

| Conjunto | Fonte | Destino |
|---|---|---|
| ROAD (Oak Ridge National Laboratory) | <https://doi.org/10.5281/zenodo.10462795> | `data/raw/road/` (`ambient/`, `attacks/`, `signal_extractions/`) |
| Car-Hacking Dataset (HCRL) | <https://ocslab.hksecurity.net/Datasets/car-hacking-dataset> | `data/raw/hcrl/` |
| can-train-and-test v1 (Lampe e Meng, 2024) | DTU Data: <https://data.dtu.dk/articles/dataset/can-train-and-test/24805533/1> (artigo: <https://doi.org/10.1016/j.cose.2024.103777>) | `data/raw/ctt/v1/extracted/can-train-and-test/` |
| CAN-MIRGU (Rajapaksha et al., 2024) | UCI: <https://doi.org/10.24432/C5H911> (artigo: <https://doi.org/10.14722/vehiclesec.2024.23043>) | `data/raw/mirgu/` (`Attack/`, `Benign/`) |

Os scripts nunca alteram `data/raw/`. Tudo o que é derivado vai para
`data/processed/` (cerca de 2,8 GB, regenerável) ou `notebooks/output/`.

## Ambiente

Python 3.12 em Linux (Ubuntu 24.04). Dependências fixadas em
`requirements.txt`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
```

A fase ao vivo usa uma interface CAN virtual, criada uma vez com
`sudo bash scripts/setup_vcan.sh`.

## Reprodução

Todos os comandos rodam da raiz do repositório. Os scripts têm semente fixa
(as avaliações com várias sementes usam 42 e mais cinco, listadas no código).

**1. Pré-processamento e features**

```bash
.venv/bin/python notebooks/01_exploracao_datasets.py       # eda_summary.json
.venv/bin/python src/preprocessing/build_processed.py      # ROAD + HCRL
.venv/bin/python src/preprocessing/ctt_build.py            # can-train-and-test
.venv/bin/python -I src/preprocessing/mirgu_build.py       # CAN-MIRGU
.venv/bin/python src/features/extract.py --window 1.0      # features w1s
.venv/bin/python src/features/absent.py                    # w1s_abs (linhas de ausência)
.venv/bin/python -I src/features/extract_e3.py             # features do ctt e do MIRGU
```

**2. Avaliação consolidada (resultados do artigo)**

```bash
.venv/bin/python -I src/detection/e4_models.py             # faixas entre sementes, SVC incluso
.venv/bin/python -I src/detection/ec_final.py --out ec_final_v2   # ~1 h
.venv/bin/python -I scripts/d99_mirgu_1f.py                # injeção de 1 quadro no MIRGU
```

**3. Fase ao vivo (requer `vcan0`)**

```bash
.venv/bin/python src/detection/train_artifact.py           # models/detector_road.joblib
.venv/bin/python src/realtime/calibrate_vcan.py            # models/streaming_theta_vcan.json
.venv/bin/python -I src/realtime/e5_live.py calib --name basic_short_0_150
.venv/bin/python -I src/realtime/e5_live.py calib --name extended_short_0_60
.venv/bin/python -I src/realtime/e5_live.py attacks --reps 10
.venv/bin/python -I src/realtime/e5_analyze.py             # e5_fase2.json
```

**4. Tabelas e figuras**

```bash
.venv/bin/python -I scripts/e7_tabelas_latex.py --md       # resultados/tabelas_latex/*.tex
.venv/bin/python figures/make_figures_e7.py                # figuras de resultados do artigo
.venv/bin/python figures/make_figures.py                   # figuras das etapas iniciais
.venv/bin/python figures/make_diagrams.py                  # diagramas esquemáticos
```

`e7_tabelas_latex.py` lê só `ec_final_v2.json` e `e5_fase2.json` e confere
os valores com as tabelas em Markdown. Com os JSONs deste repositório, as
tabelas regeneradas são idênticas às publicadas, sem precisar dos dados
brutos.

### De onde vem cada resultado

| Resultado | Script | Saída |
|---|---|---|
| Tabelas T1–T5 e apêndices (ROAD, HCRL, ctt, MIRGU) | `src/detection/ec_final.py` | `ec_final_v2.json` |
| Tabela T8 (tempo real) | `src/realtime/e5_live.py`, `e5_analyze.py` | `e5_fase2.json` |
| Faixas entre sementes, SVM | `src/detection/e4_models.py`, `svm_e4.py` | `e4_models_w1s_abs.json`, `e4_svm_tuning_w1s_abs.json` |
| Calibração por feature, interpretação do RF | `e4_stat_cal.py`, `e4_rf_interp.py` | `e4_stat_cal.json`, `e4_rf_interp.json` |
| Reanálise com bootstrap por captura | `src/detection/reanalysis.py` | `reanalise_e1_*.json` |
| Causa da FP_other no HCRL | `notebooks/11_e2_causa_hcrl.py` | `e2_causa_hcrl.json` |
| Contenção de barramento | `notebooks/08_contencao_barramento.py`, `08b_contencao_cdf.py` | `contencao_*.json` |
| Supressão no CAN-MIRGU | `src/detection/eval_mirgu.py` | `e3_mirgu_supressao.json` |
| Diagnósticos do can-train-and-test | `src/preprocessing/ctt_diag*.py`, `ctt_kidmose_check.py`, `eval_ctt.py` | `ctt_diag_*.json`, `ctt_kidmose_check.json`, `e3_ctt.json` |
| Verificações de robustez | `src/detection/pr_checks*.py`, `notebooks/10_revisao_robustez.py` | `pr_checks*.json`, `revisao_robustez_w1s.json` |
| Etapas iniciais (baseline, ML, SVM, fase 2 simulada) | `evaluate.py`, `ml.py`, `svm.py`, `svm_tuning.py`, `src/realtime/run_*.py` | `baseline_eval_*.json`, `ml_eval_w1s.json`, `svm_*.json`, `phase2_*.json` |

`ec_final.json` é a primeira versão da avaliação consolidada, substituída
por `ec_final_v2.json`. Ela foi mantida porque alguns scripts de verificação
a leem.

## Licença

Código sob a licença MIT (ver `LICENSE`). Os conjuntos de dados seguem as
licenças das fontes originais.
