"""Passo 4b: leva o xA do modelo (xa_modelo, do passo 4) para as tabelas por jogador.

Roda depois do sb_04_xa_modelo.py (e de novo sempre que o sb_03 for refeito, porque o sb_03 regrava
jogador_partida e jogador_temporada sem esta coluna):
  python -X utf8 sb_04b_xa_jogadores.py

xa_modelo = soma, por jogador e partida, da chance de gol que cada passe dele cria (todo passe conta,
não só o que virou chute). Disputa de pênaltis fora, como no resto do consumo.
"""
from __future__ import annotations

import time

import pandas as pd
import pyarrow.parquet as pq

from sb_comum import CONSUMO

ZSTD = dict(compression="zstd", compression_level=19)


def main():
    t0 = time.time()
    partes = []
    for arq in sorted((CONSUMO / "eventos").glob("*.parquet")):
        d = pq.read_table(arq, columns=["match_id", "player_id", "period", "type_name", "xa_modelo"],
                          filters=[("type_name", "==", "Pass")]).to_pandas()
        d = d[d["period"] < 5]
        partes.append(d.groupby(["match_id", "player_id"], observed=True)["xa_modelo"].sum().reset_index())
    xa = pd.concat(partes, ignore_index=True)
    xa["match_id"], xa["player_id"] = xa["match_id"].astype("int32"), xa["player_id"].astype("int32")
    xa["xa_modelo"] = xa["xa_modelo"].astype("float32")

    jp = pd.read_parquet(CONSUMO / "jogador_partida.parquet").drop(columns=["xa_modelo"], errors="ignore")
    n = len(jp)
    jp = jp.merge(xa, on=["match_id", "player_id"], how="left")
    jp["xa_modelo"] = jp["xa_modelo"].fillna(0).astype("float32")
    assert len(jp) == n
    jp.to_parquet(CONSUMO / "jogador_partida.parquet", index=False, **ZSTD)

    chave = ["competition_id", "season_id", "player_id"]
    tot = pd.read_parquet(CONSUMO / "jogador_temporada.parquet").drop(
        columns=["xa_modelo", "xa_modelo_p90", "xa_modelo_pj"], errors="ignore")
    s = jp.groupby(chave, dropna=False, observed=True)["xa_modelo"].sum().rename("xa_modelo").reset_index()
    m = len(tot)
    tot = tot.merge(s, on=chave, how="left")
    assert len(tot) == m
    tot["xa_modelo"] = tot["xa_modelo"].fillna(0).astype("float32")
    tot["xa_modelo_p90"] = (tot["xa_modelo"] / tot["minutos"] * 90).where(tot["minutos"] >= 1).astype("float32")
    tot["xa_modelo_pj"] = (tot["xa_modelo"] / tot["partidas"]).astype("float32")
    tot.to_parquet(CONSUMO / "jogador_temporada.parquet", index=False, **ZSTD)

    print(f"xa_modelo: {xa.xa_modelo.sum():,.1f} em eventos | {jp.xa_modelo.sum():,.1f} em jogador_partida | "
          f"{tot.xa_modelo.sum():,.1f} em jogador_temporada | xa_chute {jp.xa_chute.sum():,.1f} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
