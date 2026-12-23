"""Passo 7: sucesso das ações defensivas (aula de 21/12, função tag_defensive_actions do cleaning_data.R, portada para Python).

Cada ação defensiva vira "certa", "errada" ou "outra" (sem desfecho claro). Regras da aula, na mesma ordem:
  Duelo ou interceptação: "Won" / "Success..." = certa; "Lost..." = errada
  Goleiro: Success, Saved, Claim, Safe = certa; Danger = outra; qualquer outro desfecho = errada
  Recuperação de bola com falha = errada
  Bloqueio ou corte (Block, Clearance): certa se a próxima ação é do mesmo time (recuperação, falta sofrida ou passe);
      errada se é do adversário; errada se a bola saiu; senão outra
  Foi driblado (Dribbled Past) = errada; proteção de bola (Shield) = certa

Diferenças em relação à aula (decididas aqui, ver referencias/diario_do_projeto.md):
  1. Recuperação de bola SEM falha conta como certa (na aula ficava sem marcação, e só as falhas entravam).
  2. A "próxima ação" do bloqueio/corte é procurada dentro da mesma partida (na aula, a última ação de um jogo
     podia olhar para a primeira do jogo seguinte).

Saída: dados/consumo/jogador_defesa.parquet, uma linha por jogador, competição e temporada:
  def_total, def_certas, def_pct (certas / (certas + erradas)) e o mesmo por tipo de ação, e as contagens por 90 minutos.

Uso (qualquer Python com pandas e pyarrow):  python -X utf8 scripts\\sb_07_defesa.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import sb_comum as sc

COLS = ["match_id", "competition_id", "season_id", "index", "team_id", "player_id", "type_name", "duel_type_name",
        "duel_outcome_name", "interception_outcome_name", "goalkeeper_outcome_name", "ball_recovery_recovery_failure", "out"]
FORA = {"Ball Receipt*", "Pressure", "Carry", "Foul Committed", "Injury Stoppage"}
TIPO = {"Duel": "duelo", "Interception": "interceptacao", "Goal Keeper": "goleiro", "Ball Recovery": "recuperacao",
        "Block": "bloqueio_corte", "Clearance": "bloqueio_corte", "Dribbled Past": "driblado", "Shield": "protecao"}
ZSTD = dict(compression="zstd", compression_level=19)


def contem(s: pd.Series, txt: str) -> np.ndarray:
    return s.astype("string").str.contains(txt, regex=False).fillna(False).to_numpy(bool)


def marcar(ev: pd.DataFrame) -> pd.Series:
    """Devolve "certa" / "errada" / "outra" / "" para cada linha (ações fora de FORA, como na aula)."""
    d = ev[~ev.type_name.isin(FORA)].sort_values(["match_id", "index"])
    prox_time = d.groupby("match_id").team_id.shift(-1)
    prox_tipo = d.groupby("match_id").type_name.shift(-1)
    tipo = d.type_name.to_numpy(object)
    bloq = np.isin(tipo, ["Block", "Clearance"])
    prox_ok = prox_tipo.isin(["Ball Recovery", "Foul Won", "Pass"]).to_numpy(bool)
    mesmo = (prox_time == d.team_id).to_numpy(bool)
    gk = d.goalkeeper_outcome_name
    falha = d.ball_recovery_recovery_failure.astype("boolean").fillna(False).to_numpy(bool)
    saiu = d.out.astype("boolean").fillna(False).to_numpy(bool)
    cond = [contem(d.duel_outcome_name, "Won"), contem(d.duel_outcome_name, "Success"), contem(d.duel_outcome_name, "Lost"),
            contem(d.interception_outcome_name, "Won"), contem(d.interception_outcome_name, "Success"),
            contem(d.interception_outcome_name, "Lost"),
            contem(gk, "Success"), contem(gk, "Saved"), contem(gk, "Claim"), contem(gk, "Safe"), contem(gk, "Danger"),
            gk.notna().to_numpy(bool),
            falha,
            (tipo == "Ball Recovery") & ~falha,                              # diferença 1 (ver o topo)
            bloq & prox_ok & mesmo, bloq & prox_ok & ~mesmo & prox_time.notna().to_numpy(bool), bloq & saiu, bloq,
            tipo == "Dribbled Past", tipo == "Shield"]
    res = ["certa", "certa", "errada", "certa", "certa", "errada", "certa", "certa", "certa", "certa", "outra", "errada",
           "errada", "certa", "certa", "errada", "errada", "outra", "errada", "certa"]
    return pd.Series(np.select(cond, res, ""), index=d.index)


def main() -> None:
    t0 = time.time()
    arqs = sorted((sc.CONSUMO / "eventos").glob("*.parquet"))
    partes, cont = [], []
    for k, arq in enumerate(arqs, 1):
        ev = pd.read_parquet(arq, columns=COLS)
        ev["marca"] = marcar(ev).reindex(ev.index).fillna("")
        ev = ev[ev.marca != ""]
        cont.append(ev.groupby(["type_name", "marca"], observed=True).size())
        ev["acao"] = ev.type_name.map(TIPO).fillna("outro")
        ev = ev[ev.player_id.notna()]
        g = (ev.assign(certa=ev.marca.eq("certa"), errada=ev.marca.eq("errada"))
             .groupby(["competition_id", "season_id", "player_id", "acao"], observed=True)[["certa", "errada"]].sum().reset_index())
        partes.append(g)
        print(f"  {k:>2}/{len(arqs)} {arq.stem}: {len(ev):,} ações defensivas".replace(",", "."), flush=True)

    g = pd.concat(partes)
    chave = ["competition_id", "season_id", "player_id"]
    larga = g.pivot_table(index=chave, columns="acao", values=["certa", "errada"], aggfunc="sum", fill_value=0)
    out = pd.DataFrame(index=larga.index)
    for a in sorted(g.acao.unique()):
        c, e = larga[("certa", a)], larga[("errada", a)]
        out[f"def_{a}_certas"], out[f"def_{a}_total"] = c, c + e
        out[f"def_{a}_pct"] = (100 * c / (c + e)).where(c + e > 0)
    c, e = larga["certa"].sum(axis=1), larga["errada"].sum(axis=1)
    out["def_certas"], out["def_total"] = c, c + e
    out["def_pct"] = (100 * c / (c + e)).where(c + e > 0)
    out = out.reset_index()

    jt = pd.read_parquet(sc.CONSUMO / "jogador_temporada.parquet", columns=chave + ["minutos"])
    out = out.merge(jt, on=chave, how="left")
    for col in [c_ for c_ in out.columns if c_.endswith(("_certas", "_total"))]:
        out[f"{col}_p90"] = (out[col] / out.minutos * 90).where(out.minutos >= 1)
    for col in out.columns:
        if out[col].dtype == "float64":
            out[col] = out[col].astype("float32")
    destino = sc.CONSUMO / "jogador_defesa.parquet"
    out.to_parquet(destino, index=False, **ZSTD)
    assert len(pd.read_parquet(destino)) == len(out)

    resumo = pd.concat(cont).groupby(level=[0, 1]).sum().unstack(fill_value=0)
    log = sc.PROJETO / "referencias" / "log_defesa.txt"
    log.write_text(f"Ações defensivas marcadas por tipo e desfecho (todas as {len(arqs)} competições-temporada)\n\n"
                   f"{resumo.to_string()}\n\nJogadores-temporada: {len(out):,}\nTempo: {time.time() - t0:.0f} s\n", encoding="utf-8")
    print(resumo.to_string())
    print(f"salvo: {destino} ({len(out):,} jogadores-temporada) em {time.time() - t0:.0f} s".replace(",", "."))


if __name__ == "__main__":
    main()
