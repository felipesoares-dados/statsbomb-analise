"""Passo 4: xA por modelo (localização + tipo do passe), adicionado à camada de consumo.

Ideia da aula: xA = assistência esperada a partir de ONDE o passe começa/termina e de QUE TIPO ele é.
Alvo: xa_chute (xG do chute que o passe gerou; 0 se não gerou chute). O modelo estima o valor
esperado desse alvo para qualquer passe, mesmo os que não viraram chute.

Validação honesta (sem vazamento): as partidas são divididas em 2 metades (match_id par/ímpar).
O modelo treinado numa metade prevê a outra, e vice-versa (previsão fora da amostra para todo passe).
Comparação obrigatória com o modelo burro (DummyRegressor = média), como no template do curso.

Precisa de scikit-learn:
  python -X utf8 sb_04_xa_modelo.py
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, roc_auc_score

from sb_comum import CONSUMO, REFERENCIAS

ZSTD = dict(compression="zstd", compression_level=19)
AMOSTRA_TREINO = 1_200_000  # passes por metade (limite de RAM da máquina: 8 GB)
SEMENTE = 42
XA_MAX = 0.95

NUM = ["location_x_m", "location_y_m", "pass_end_location_x_m", "pass_end_location_y_m",
       "pass_length_m", "pass_angle", "dist_gol_m", "dist_gol_fim_m"]
BOOL = ["pass_cross", "pass_cut_back", "pass_switch", "under_pressure", "para_area"]
CAT = ["pass_height_name", "pass_type_name", "pass_body_part_name", "pass_technique_name", "play_pattern_name"]
COLS = ["id", "match_id", "type_name", "xa_chute"] + NUM + BOOL + CAT


def ler_passes(arq) -> pd.DataFrame:
    df = pq.read_table(arq, columns=COLS, filters=[("type_name", "==", "Pass")]).to_pandas()
    return df


def matriz(df: pd.DataFrame, categorias: dict) -> pd.DataFrame:
    X = df[NUM].astype("float32").copy()
    for c in BOOL:
        X[c] = df[c].fillna(False).astype("int8")
    for c in CAT:
        X[c] = pd.Categorical(df[c].astype("string").fillna("nenhum"), categories=categorias[c])
    return X


def main():
    t0 = time.time()
    arqs = sorted((CONSUMO / "eventos").glob("*.parquet"))
    rng = np.random.default_rng(SEMENTE)
    # 1) amostra de treino por metade + categorias
    partes = {0: [], 1: []}
    categorias = {c: set() for c in CAT}
    total = 0
    for arq in arqs:
        p = ler_passes(arq)
        total += len(p)
        for c in CAT:
            categorias[c] |= set(p[c].astype("string").fillna("nenhum").unique())
        for m in (0, 1):
            q = p[p["match_id"] % 2 == m]
            partes[m].append(q.sample(frac=0.55, random_state=SEMENTE))
    categorias = {c: sorted(v) for c, v in categorias.items()}
    print(f"passes no total: {total:,} | {time.time()-t0:.0f}s", flush=True)
    modelos, dummies = {}, {}
    for m in (0, 1):
        tr = pd.concat(partes[m], ignore_index=True)
        tr = tr.sample(n=min(len(tr), AMOSTRA_TREINO), random_state=SEMENTE)
        X, y = matriz(tr, categorias), tr["xa_chute"].astype("float32")
        # folhas grandes + regularização: com folhas pequenas a ligação log da Poisson explodia em regiões raras
        # (passes curtos dentro da pequena área chegaram a xA 23.579 na 1ª rodada)
        modelos[m] = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.08,
                                                   min_samples_leaf=300, l2_regularization=1.0,
                                                   categorical_features="from_dtype", early_stopping=True,
                                                   random_state=SEMENTE).fit(X, y)
        dummies[m] = DummyRegressor().fit(X, y)
        print(f"modelo metade {m}: treinado em {len(tr):,} passes | {time.time()-t0:.0f}s", flush=True)
        del tr, X, y
    partes = None
    # 2) previsão fora da amostra e gravação no consumo
    aval = []
    for arq in arqs:
        tab = pq.read_table(arq)
        tipo = tab.column("type_name").to_pandas().astype(str)
        mids = tab.column("match_id").to_numpy()
        xa = np.full(len(tipo), np.nan, dtype="float32")
        passe = (tipo == "Pass").to_numpy()
        if passe.any():
            p = tab.select(COLS).filter(pa.array(passe)).to_pandas()
            X = matriz(p, categorias)
            metade = (p["match_id"] % 2).to_numpy()
            pred = np.where(metade == 0, modelos[1].predict(X), modelos[0].predict(X))
            pred = np.clip(pred, 0, XA_MAX).astype("float32")      # xA é uma chance de gol: fica entre 0 e 1
            dum = np.where(metade == 0, dummies[1].predict(X), dummies[0].predict(X)).astype("float32")
            xa[passe] = pred
            aval.append(pd.DataFrame({"y": p["xa_chute"].to_numpy(), "pred": pred, "dummy": dum}))
        if "xa_modelo" in tab.column_names:
            tab = tab.drop_columns(["xa_modelo"])
        tab = tab.append_column("xa_modelo", pa.array(xa))
        tmp = arq.with_suffix(".tmp")
        pq.write_table(tab, tmp, **ZSTD)
        assert pq.read_metadata(tmp).num_rows == len(tipo)
        tmp.replace(arq)
        del tab
    a = pd.concat(aval, ignore_index=True)
    gerou = a["y"] > 0
    res = {
        "passes_avaliados": int(len(a)),
        "mse_modelo": float(mean_squared_error(a["y"], a["pred"])),
        "mse_dummy": float(mean_squared_error(a["y"], a["dummy"])),
        "auc_passe_gerou_chute_modelo": float(roc_auc_score(gerou, a["pred"])),
        "soma_xa_chute": float(a["y"].sum()),
        "soma_xa_modelo": float(a["pred"].sum()),
        "passes_no_teto": int((a["pred"] >= XA_MAX).sum()),
    }
    res["ganho_mse_vs_dummy_%"] = 100 * (1 - res["mse_modelo"] / res["mse_dummy"])
    (REFERENCIAS / "xa_modelo_validacao.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), f"| {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
