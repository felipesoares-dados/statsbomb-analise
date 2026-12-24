r"""Dados do painel da Copa de 2022 (painel_copa/index.html), com as funções dos Passos 04, 05 e 06.
Uso (ambiente machine_learning): python -X utf8 scripts/copa_dados.py   (antes, scripts/copa_espaco.py para os mapas de espaço)"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
P = Path(__file__).resolve().parents[1]; T = P / "painel_copa"
sys.path[:0] = [str(P / "notebooks"), str(P.parent / "Site_Estudos")]
import fichas as fi                                # noqa: E402  nomes dos países em português
from src import mcda, zscore                       # noqa: E402
from src import modelo_jogo as mj                  # noqa: E402
from src.config import CONSUMO, LIMPOS             # noqa: E402
from src.relatorio import carregar_minutos, nome_curto  # noqa: E402

C, S = 43, 106
t0 = time.time(); marca = lambda n: print(f"[{time.time() - t0:.0f}s] {n}", flush=True)
FASE = {"Group Stage": "Fase de grupos", "Round of 16": "Oitavas", "Quarter-finals": "Quartas", "Semi-finals": "Semifinal", "3rd Place Final": "3º lugar", "Final": "Final"}
num = lambda v, c=2: None if v is None or pd.isna(v) else (int(v) if float(v) == int(v) else round(float(v), c))
# [grupo, nome, coluna, casas, sentido] sentido: 1 = maior é melhor, -1 = menor é melhor, 0 = só estilo
TIME_MET = [["Com a bola", "Minutos com a bola", "min_posse", 1, 0], ["Com a bola", "Passes curtos para sair de trás", "constr_passes_curtos_pj", 0, 0],
            ["Com a bola", "Passes longos para sair de trás", "constr_passes_longos_pj", 0, 0], ["Com a bola", "Domínio do campo de ataque", "field_tilt", 0, 1],
            ["Ataque", "Finalizações", "chutes_pj", 1, 1], ["Ataque", "Gols esperados", "xg_pj", 2, 1], ["Ataque", "Grandes chances", "grandes_chances_pj", 1, 1], ["Ataque", "Finaliza logo depois de roubar", "trans_of_chute_15s_pct", 1, 1],
            ["Defesa", "Finalizações sofridas", "chutes_contra_pj", 1, -1], ["Defesa", "Gols esperados sofridos", "xg_contra_pj", 2, -1], ["Defesa", "Sofre finalização logo depois de perder", "trans_def_adv_chute_15s_pct", 1, -1], ["Defesa", "Passes nas costas da defesa que chegam", "pct_costas_certos", 0, -1],
            ["Pressão", "Pressões", "pressoes_pj", 0, 0], ["Pressão", "Pressões logo depois de perder a bola", "contrapressao_pj", 0, 0], ["Pressão", "Pressiona no campo de ataque", "pressoes_ultimo_terco_pct", 0, 0],
            ["Bola parada", "Gols esperados de bola parada", "bp_xg_favor_pj", 2, 1], ["Bola parada", "Gols esperados sofridos de bola parada", "bp_xg_contra_pj", 2, -1]]
PCT = {"field_tilt", "trans_of_chute_15s_pct", "trans_def_adv_chute_15s_pct", "pct_costas_certos", "pressoes_ultimo_terco_pct"}


def zonas(d: pd.DataFrame, ny: int) -> list[int]:
    """Quantas ações em cada zona (6 faixas do campo x ny corredores), da defesa para o ataque."""
    x = np.clip((d.location_x.to_numpy(float) / 120 * 6).astype(int), 0, 5); y = np.clip((d.location_y.to_numpy(float) / 80 * ny).astype(int), 0, ny - 1)
    return np.bincount(x * ny + y, minlength=6 * ny).tolist()


def mapas_jogador(d: pd.DataFrame) -> dict[str, dict]:
    """Pontos e linhas de cada jogador (Passo 02): passes para finalização, conduções que avançam, dribles e perdas."""
    r = lambda v: 0 if pd.isna(v) else round(float(v))
    lin = lambda q, a, b, *ex: {i: [[r(l.location_x), r(l.location_y), r(getattr(l, a)), r(getattr(l, b)), *[int(f(l)) for f in ex]] for l in g.itertuples()] for i, g in q.groupby("player_id")}
    pon = lambda q, f: {i: [[r(l.location_x), r(l.location_y), int(f(l))] for l in g.itertuples()] for i, g in q.groupby("player_id")}
    return {"pf": lin(d[(d.type_name == "Pass") & (d.pass_shot_assist | d.pass_goal_assist)], "pass_end_location_x", "pass_end_location_y", lambda l: l.pass_goal_assist),
            "co": lin(d[(d.type_name == "Carry") & d.conducao_progressiva & d.carry_end_location_x.notna()], "carry_end_location_x", "carry_end_location_y"),
            "dr": pon(d[d.type_name == "Dribble"], lambda l: l.dribble_outcome_name == "Complete"),
            "pe": pon(d[d.type_name.isin(["Dispossessed", "Miscontrol"])], lambda l: l.type_name == "Dispossessed")}


def rede(e: pd.DataFrame, p: pd.DataFrame) -> dict:
    """Rede de passes de cada seleção em cada jogo (Passo 02): os 11 com mais minutos, posição média e as duplas que mais trocaram passes."""
    jp = pd.read_parquet(CONSUMO / "jogador_partida.parquet", filters=[("competition_id", "==", C), ("season_id", "==", S)])
    pa = pd.read_parquet(CONSUMO / "eventos" / f"{C}_{S}.parquet", columns=["match_id", "period", "team_name", "team_id", "player_id", "player_name", "jogador_apelido", "type_name", "passe_certo",
                         "pass_recipient_id", "location_x", "location_y", "pass_end_location_x", "pass_end_location_y"])
    pa = pa[pa.period < 5]; nm = pa.dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id"); nm = {i: nome_curto(l.player_name, l.jogador_apelido) for i, l in nm.iterrows()}
    pa = pa[(pa.type_name.astype(str) == "Pass") & pa.passe_certo.astype("boolean").fillna(False)]; out = {}
    for (m, tn, ti), q in pa.groupby(["match_id", "team_name", "team_id"], observed=True):
        top = list(jp[(jp.match_id == m) & (jp.team_id == ti)].nlargest(11, "minutos").player_id); q = q[q.player_id.isin(top) & q.pass_recipient_id.isin(top)]
        pos = pd.concat([q[["player_id", "location_x", "location_y"]], q[["pass_recipient_id", "pass_end_location_x", "pass_end_location_y"]].set_axis(["player_id", "location_x", "location_y"], axis=1)]).groupby("player_id").mean()
        n = q.groupby("player_id").size(); par = pd.DataFrame({"a": np.minimum(q.player_id, q.pass_recipient_id), "b": np.maximum(q.player_id, q.pass_recipient_id)}).groupby(["a", "b"]).size()
        corte = max(3, int(round(par.quantile(.6)))); par = par[par >= corte]; ordem = list(pos.index)
        out[(int(m), str(tn))] = {"c": corte, "n": [[nm.get(i, "?"), round(float(pos.at[i, "location_x"])), round(float(pos.at[i, "location_y"])), int(n.get(i, 0))] for i in ordem], "l": [[ordem.index(a), ordem.index(b), int(v)] for (a, b), v in par.items()]}
    return out


def main():
    e = mj.carregar(C, S); mins = carregar_minutos(C, S); marca("eventos")
    e5 = pd.read_parquet(CONSUMO / "eventos" / f"{C}_{S}.parquet", columns=["match_id", "period", "team_name", "type_name", "shot_outcome_name"])
    pen = e5[(e5.period == 5) & (e5.type_name.astype(str) == "Shot") & (e5.shot_outcome_name.astype(str) == "Goal")].groupby(["match_id", "team_name"], observed=True).size()
    pen5 = set(e5[e5.period == 5].match_id)
    t = mj.tabela_times(e).join(mj.transicoes(e), rsuffix="_tr")
    d3 = pd.read_parquet(CONSUMO / "espaco_360" / "time_partida_360.parquet").query("competition_id == @C and season_id == @S")
    t = t.join(d3.groupby("defensor")[["pct_costas_certos"]].mean()); marca("seleções")
    p = pd.read_parquet(LIMPOS / "partidas.parquet").query("competition_id == @C and season_id == @S").sort_values(["match_date", "kick_off"])
    s = mj.chutes(e); esp = json.loads((T / "espaco.json").read_text(encoding="utf-8")) if (T / "espaco.json").exists() else {}
    R = {"gol": 2, "no alvo": 1, "errado": 0}
    ponto = lambda q: [[round(r.location_x, 1), round(r.location_y, 1), round(float(r.shot_statsbomb_xg or 0), 3), R[r.resultado]] for r in q.itertuples() if r.shot_type_name != "Penalty"]
    jogos, por = [], {}
    xgj = s.groupby(["match_id", "team_name"]).shot_statsbomb_xg.sum(); nch = s.groupby(["match_id", "team_name"]).size()
    for q in p.itertuples():
        a, b = str(q.home_team_name), str(q.away_team_name)
        for eu, ele, g, c in ((a, b, q.home_score, q.away_score), (b, a, q.away_score, q.home_score)):
            por.setdefault(eu, []).append({"m": int(q.match_id), "f": FASE[str(q.competition_stage_name)], "v": fi.PAIS[ele], "g": int(g), "c": int(c), "pe": [int(pen.get((q.match_id, eu), 0)), int(pen.get((q.match_id, ele), 0))] if q.match_id in pen5 else None,
                                         "x": [round(float(xgj.get((q.match_id, eu), 0)), 4), round(float(xgj.get((q.match_id, ele), 0)), 4)], "n": [int(nch.get((q.match_id, eu), 0)), int(nch.get((q.match_id, ele), 0))], "d": str(q.match_date)[:10]})
    acd = e[((e.type_name == "Duel") & (e.duel_type_name == "Tackle")) | e.type_name.isin(["Interception", "Ball Recovery", "Block", "Clearance"])]
    sel = []
    for k in t.index:
        sel.append({"n": fi.PAIS[k], "v": [num(t.at[k, c], 5) for _, _, c, *_ in TIME_MET], "j": por[k], "ch": ponto(s[s.team_name == k]), "so": ponto(s[s.adversario == k]),
                    "pr": zonas(e[(e.type_name == "Pressure") & (e.team_name == k)], 3), "re": zonas(acd[acd.team_name == k], 3), "e": esp.get(k)})
    redes = rede(e, p)
    for x, k in zip(sel, t.index):
        for j in x["j"]: j["rd"] = redes[(j["m"], k)]
    sel.sort(key=lambda x: fi.slug(x["n"]))
    # ---------------------------------------------------------------- jogadores
    jog, _ = fi.copa(); d = e[e.player_id.notna()]
    jp = pd.read_parquet(CONSUMO / "jogador_partida.parquet", filters=[("competition_id", "==", C), ("season_id", "==", S)]); jp = jp[jp.minutos > 0]
    nome = jp.groupby("player_id").player_name.first(); porn = {str(v): int(k) for k, v in nome.items()}; assert len(porn) == len(nome)
    posi = zscore.comp.posicao_principal().query("competition_id == @C and season_id == @S").set_index("player_id").grupo
    rit = {}
    for k in t.index:
        r = mj.ritmo(e, mins, k); cs = ["acoes_p90", "passes_p90", "pressoes_p90", "tempo_bola_s"]; md = [float(np.average(r[c].fillna(r[c].mean()), weights=r.minutos)) for c in cs]
        for i, l in r.iterrows():
            rit[int(i)] = [[num(l[c], 1), round(m, 1)] for c, m in zip(cs, md)]
    marca("ritmo")
    ac = d[d.type_name.isin(list(mj.COM_BOLA))]; zz = {i: zonas(g, 4) for i, g in ac.groupby("player_id")}; sj = {i: g for i, g in s.groupby("player_id")}
    mapas = mapas_jogador(d)
    gj = d[(d.type_name == "Shot") & (d.shot_outcome_name == "Goal")].groupby(["player_id", "match_id"]).size(); aj = d[(d.type_name == "Pass") & d.pass_goal_assist].groupby(["player_id", "match_id"]).size()
    ordem = {int(m): i for i, m in enumerate(p.match_id)}; mj_ = {i: sorted(g.itertuples(), key=lambda r: ordem[int(r.match_id)]) for i, g in jp.groupby("player_id")}
    for x in jog:
        i = porn[x["k"]]; x["i"] = i; g = posi.get(i); x["o"] = "Goleiro" if x["g"] else (g if isinstance(g, str) else ""); q = sj.get(i)
        x["z"], x["s"], x["r"] = zz.get(i), ponto(q) if q is not None else [], rit.get(i)
        x["j"] = [[int(r.match_id), round(float(r.minutos)), int(gj.get((i, r.match_id), 0)), int(aj.get((i, r.match_id), 0))] for r in mj_[i]]; x["m"] = round(sum(float(r.minutos) for r in mj_[i]))
        x.update({k: v.get(i, []) for k, v in mapas.items()}); x.pop("k")
    marca("jogadores")
    # ---------------------------------------------------------------- comparar e melhores por posição (Passos 05 e 06)
    b = mcda.base(mcda.COPA_2022, 270); crit = list(mcda.CRITERIOS); comp = []
    pesos = {k: [round(float(v), 4) for v in mcda.ahp(mcda.JULGAMENTOS[k])[0]] for k in mcda.POSICOES}
    for r in b.itertuples():
        cat = [float(b.at[r.Index, c]) for c in mcda.CATS]
        comp.append({"i": int(r.player_id), "n": r.nome, "t": fi.PAIS[r.time], "o": r.grupo, "m": round(r.minutos), "p": [round(float(getattr(r, f"n_{c}"))) if pd.notna(getattr(r, f"n_{c}")) else None for c in crit],
                     "v": [num(getattr(r, c), 1 if c in ("passes", "pct_pressionado") else 2) for c in crit], "c": [round(v, 1) for v in cat], "nota": round(float(np.dot(cat, pesos[r.grupo])), 1)})
    tj = mj.tabela_jogadores(e, mins); tj["grupo"] = posi.reindex(tj.index); fr = tj[tj.grupo.isin(["Meia", "Ponta", "Centroavante"])].copy()
    pc = pd.DataFrame({c: fr[f"{c}_p90"].rank(pct=True) if mj.MET_IND[c][1] else 1 - fr[f"{c}_p90"].rank(pct=True) for c in mj.MET_IND}); fr["nota"] = 100 * pc.mean(axis=1)
    top = [{"i": int(i), "n": r.nome, "t": fi.PAIS[r.time], "m": round(r.minutos), "nota": round(r.nota, 1), "v": [round(float(r[f"{c}_p90"]), 2) for c in mj.MET_IND], "p": [round(100 * float(pc.at[i, c])) for c in mj.MET_IND]}
           for i, r in fr.sort_values("nota", ascending=False).head(20).iterrows()]
    marca("comparar")
    nomes = {**{c: n for c, n in mcda.CRITERIOS.items()}}
    dados = {"tm": [[g, n, casas, sentido, int(m in PCT)] for g, n, m, casas, sentido in TIME_MET], "sel": sel, "jog": jog, "comp": comp,
             "crit": [[nomes[c], mcda.CAT_DE[c], int(c in mcda.INVERTIDOS), int(c == "pct_pressionado")] for c in crit], "cats": mcda.CATS, "pesos": pesos, "top": top, "frente": len(fr)}
    f = T / "dados.json"; f.write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n"); print("KB:", {k: len(json.dumps(v, ensure_ascii=False)) // 1024 for k, v in dados.items()})
    ar = next(x for x in sel if x["n"] == "Argentina"); print([(m[1], v) for m, v in zip(TIME_MET, ar["v"])]); print([(j["f"], j["v"], j["g"], j["c"], j["pe"], j["x"], j["n"]) for j in ar["j"]])
    sp = s[s.shot_type_name != "Penalty"].groupby("team_name").shot_statsbomb_xg.sum() / mj.jogos(e); print("sem pênalti, gols esperados por jogo:", round(sp["Argentina"], 2), "posição", int((sp > sp["Argentina"]).sum()) + 1, "| pênaltis dela no jogo:", int(((s.team_name == "Argentina") & (s.shot_type_name == "Penalty")).sum()), "| média", round(sp.mean(), 2))
    sc = s[s.shot_type_name != "Penalty"].groupby("adversario").shot_statsbomb_xg.sum() / mj.jogos(e); print("sofridos sem pênalti:", round(sc["Argentina"], 2), "posição", int((sc < sc["Argentina"]).sum()) + 1)
    print("mínimo 270:", len(comp), pd.Series([c["o"] for c in comp]).value_counts().to_dict())
    for o in mcda.POSICOES: print(o, [(c["n"], c["nota"]) for c in sorted((c for c in comp if c["o"] == o), key=lambda c: -c["nota"])[:4]])
    print("top:", [(x["n"], x["nota"]) for x in top[:5]]); me = next(x for x in jog if x["n"].startswith("Lionel Messi")); print({k: v for k, v in me.items() if k != "s"})


if __name__ == "__main__":
    main()
