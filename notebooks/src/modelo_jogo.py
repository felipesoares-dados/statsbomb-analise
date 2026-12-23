"""Modelo de jogo de um time numa competição (Passo 04): construção, progressão, pressão, defesa e bola parada.

Tudo sai dos eventos da StatsBomb (camada de consumo, em metros). Cada evento vem orientado para o ataque de QUEM FAZ a
ação; para saber onde está a bola do ponto de vista do time com a posse, a ação do adversário é espelhada (bx, by).

Definições (as mesmas do notebook):
  terços            defensivo x < 36,6 m | médio 36,6 a 73,2 m | último x > 73,2 m (campo de 109,7 m)
  tempo por terço   tempo entre um evento e o próximo da MESMA posse (limite de 15 s por intervalo), somado pelo terço
                    onde a bola estava no primeiro evento
  passe longo       32 m ou mais (35 jardas); curto = abaixo disso
  progressivo 15 m  passe de bola rolando que aproxima a bola do gol adversário em 15 m ou mais
  posse mantida     depois do tiro de meta, a mesma posse tem mais alguma ação com bola do time (a posse da StatsBomb
                    só muda quando o adversário controla a bola)
  PPDA              passes do adversário (bola rolando) nos 60% do campo dele ÷ ações defensivas do time nessa zona
                    (desarme, interceptação, falta cometida, foi driblado). Menor = pressiona mais
"""
from __future__ import annotations

from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mplsoccer import VerticalPitch
import numpy as np
import pandas as pd

from .config import CAMPO_X, CAMPO_Y, CONSUMO

T1, T2 = CAMPO_X / 3, 2 * CAMPO_X / 3
LONGO_M, PROG_M, GAP_MAX = 32.0, 15.0, 15.0
BOLA_PARADA = {"Goal Kick", "Corner", "Free Kick", "Throw-in", "Kick Off"}
COM_BOLA = {"Pass", "Carry", "Dribble", "Shot", "Ball Receipt*", "Miscontrol", "Dispossessed"}
AZUL, LARANJA, CINZA, VERDE, VERMELHO = "#1a73e8", "#e8710a", "#9aa0a6", "#188038", "#d93025"
# cores da seleção analisada (Argentina): celeste da camisa, celeste escuro para texto/contorno e o dourado do sol da bandeira
CELESTE, CELESTE_ESCURO, DOURADO = "#6CACE4", "#2B6CB0", "#F6B40E"
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
CMAP_TIME = LinearSegmentedColormap.from_list("celeste", ["#ffffff", "#cfe5f7", CELESTE, CELESTE_ESCURO])
LINHA = "#5f6368"
COLS = ["match_id", "index", "period", "timestamp_s", "possession", "possession_team_name", "team_name", "player_id", "player_name",
        "jogador_apelido", "type_name", "pass_type_name", "play_pattern_name", "location_x", "location_y", "location_x_m",
        "location_y_m", "pass_end_location_x", "pass_end_location_y", "pass_end_location_x_m", "pass_length_m", "passe_certo",
        "pass_cross", "pass_shot_assist", "pass_goal_assist", "duel_type_name", "duel_outcome_name", "dist_gol_m", "dist_gol_fim_m",
        "shot_outcome_name", "shot_statsbomb_xg", "shot_type_name", "counterpress", "carry_end_location_x", "carry_end_location_y",
        "conducao_progressiva", "entrada_area", "dribble_outcome_name", "xa_modelo"]


# ------------------------------------------------------------------------------------------------ dados
@lru_cache(maxsize=2)
def carregar(competition_id: int, season_id: int) -> pd.DataFrame:
    e = pd.read_parquet(CONSUMO / "eventos" / f"{competition_id}_{season_id}.parquet", columns=COLS)
    e = e[e.period <= 4].sort_values(["match_id", "index"]).reset_index(drop=True)      # sem disputa de pênaltis
    for c in ["passe_certo", "pass_cross", "pass_shot_assist", "pass_goal_assist", "counterpress", "conducao_progressiva", "entrada_area"]:
        e[c] = e[c].astype("boolean").fillna(False).astype(bool)
    for c in ["team_name", "possession_team_name", "type_name", "pass_type_name", "play_pattern_name"]:
        e[c] = e[c].astype("string")
    mesmo = (e.team_name == e.possession_team_name).fillna(False).to_numpy(bool)
    e["do_time_da_posse"] = mesmo
    e["bx"] = np.where(mesmo, e.location_x_m, CAMPO_X - e.location_x_m)               # bola vista pelo time com a posse
    e["by"] = np.where(mesmo, e.location_y_m, CAMPO_Y - e.location_y_m)
    g = e.groupby(["match_id", "period"])
    mesma_posse = g.possession.shift(-1) == e.possession
    e["dt"] = (g.timestamp_s.shift(-1) - e.timestamp_s).where(mesma_posse).clip(0, GAP_MAX)
    e["terco"] = pd.cut(e.bx, [-1, T1, T2, CAMPO_X + 1], labels=["defensivo", "médio", "último"])
    adv = e.groupby("match_id").team_name.agg(lambda s: list(s.dropna().unique()))
    e["adversario"] = [next((t for t in adv[m] if t != tm), None) for m, tm in zip(e.match_id, e.team_name)]
    e["bola_rolando"] = ~e.pass_type_name.isin(list(BOLA_PARADA)).fillna(False)
    return e


def jogos(e: pd.DataFrame) -> pd.Series:
    return e.groupby("team_name").match_id.nunique()


def posicao(v: float, serie: pd.Series, n_txt: str = "seleções", maior_melhor: bool | None = None) -> str:
    """"o 3º maior entre 32 seleções" (ou "menor"), sem ambiguidade."""
    s = serie.dropna().to_numpy(float)
    maior, menor = int((s > v + 1e-9).sum()), int((s < v - 1e-9).sum())
    if maior <= menor:
        t = "o maior" if maior == 0 else f"o {maior + 1}º maior"
    else:
        t = "o menor" if menor == 0 else f"o {menor + 1}º menor"
    return f"{t} entre {len(s)} {n_txt}"


# ------------------------------------------------------------------------------------------------ métricas de time
def tempo_por_terco(e: pd.DataFrame) -> pd.DataFrame:
    """Minutos por jogo com a posse em cada terço e % do tempo de posse."""
    t = e[e.dt.notna() & e.terco.notna()].groupby(["possession_team_name", "terco"], observed=True).dt.sum().unstack(fill_value=0) / 60
    t = t.div(jogos(e), axis=0)
    pct = 100 * t.div(t.sum(axis=1), axis=0)
    out = t.add_prefix("min_").join(pct.add_prefix("pct_"))
    out["min_posse"] = t.sum(axis=1)
    return out


def field_tilt(e: pd.DataFrame) -> pd.Series:
    """% das ações com bola no último terço que são do time (contra as do adversário no último terço dele), nos jogos do time."""
    a = e[e.do_time_da_posse & e.type_name.isin(list(COM_BOLA)) & (e.location_x_m > T2)]
    d = a.groupby(["match_id", "team_name"]).size().rename("n").reset_index()
    d["tot"] = d.groupby("match_id").n.transform("sum")
    g = d.groupby("team_name")
    return (100 * g.n.sum() / g.tot.sum()).rename("field_tilt")


def futuro_max(e: pd.DataFrame) -> pd.Series:
    """Maior bx que o time com a posse alcança daqui até o fim da posse (para saber se a jogada avançou)."""
    v = e.bx.where(e.do_time_da_posse & e.type_name.isin(list(COM_BOLA)))
    return v[::-1].groupby([e.match_id[::-1], e.possession[::-1]]).cummax()[::-1]


def tiros_de_meta(e: pd.DataFrame) -> pd.DataFrame:
    tm = e[e.pass_type_name == "Goal Kick"].copy()
    com_bola = e[e.do_time_da_posse & e.type_name.isin(list(COM_BOLA - {"Ball Receipt*"}))]
    acoes = com_bola.groupby(["match_id", "possession"]).index.max()
    ult = acoes.reindex(pd.MultiIndex.from_frame(tm[["match_id", "possession"]])).to_numpy()
    tm["mantida"] = ult > tm["index"].to_numpy()
    tm["longo"] = tm.pass_length_m >= LONGO_M
    fm = futuro_max(e)
    chutes = e[e.type_name == "Shot"].groupby(["match_id", "possession"]).size()
    tm["chute_na_posse"] = chutes.reindex(pd.MultiIndex.from_frame(tm[["match_id", "possession"]])).fillna(0).to_numpy() > 0
    return tm


def construcao(e: pd.DataFrame) -> pd.DataFrame:
    """Passes de bola rolando que saem do terço defensivo: curtos x longos, acerto e se a jogada chegou ao meio."""
    p = e[(e.type_name == "Pass") & e.bola_rolando & e.do_time_da_posse & (e.location_x_m < T1)].copy()
    p["longo"] = p.pass_length_m >= LONGO_M
    fm = futuro_max(e)
    p["levou_ao_meio"] = p.passe_certo & (fm.loc[p.index] >= T1)
    return p


def progressao(e: pd.DataFrame) -> pd.DataFrame:
    """Cada posse que passou pelo terço médio: chegou ao último terço (direto ou depois de voltar), voltou e não chegou, ou parou no meio."""
    a = e[e.do_time_da_posse & e.type_name.isin(list(COM_BOLA)) & e.bx.notna()]
    linhas = []
    for (m, pos), g in a.groupby(["match_id", "possession"], sort=False):
        x = g.bx.to_numpy()
        meio = np.flatnonzero((x >= T1) & (x <= T2))
        if x[0] > T2 or not len(meio):                  # começou no último terço, ou nunca passou pelo meio
            continue
        depois = x[meio[0]:]
        chegou = np.flatnonzero(depois > T2)
        voltou = np.flatnonzero(depois < T1)
        if len(chegou):
            cls = "voltou ao 1º terço e depois chegou" if len(voltou) and voltou[0] < chegou[0] else "chegou ao último terço direto"
        else:
            cls = "voltou ao 1º terço e não chegou" if len(voltou) else "parou no terço médio"
        linhas.append((m, pos, g.team_name.iloc[0], cls))
    return pd.DataFrame(linhas, columns=["match_id", "possession", "team_name", "resultado"])


def ppda(e: pd.DataFrame) -> pd.Series:
    passes = e[(e.type_name == "Pass") & e.bola_rolando & (e.location_x_m < 0.6 * CAMPO_X)]
    n_pass = passes.groupby("adversario").size()                      # passes que o adversário do time deu
    d = e[(e.location_x_m > 0.4 * CAMPO_X) & (((e.type_name == "Duel") & (e.duel_type_name == "Tackle"))
                                             | e.type_name.isin(["Interception", "Foul Committed", "Dribbled Past"]))]
    n_def = d.groupby("team_name").size()
    return (n_pass / n_def).rename("ppda")


def recuperacoes(e: pd.DataFrame) -> pd.DataFrame:
    """Posses que começam com recuperação ou interceptação: onde, e se viraram chute."""
    a = e[e.do_time_da_posse].groupby(["match_id", "possession"]).head(1)
    rec = a[a.type_name.isin(["Ball Recovery", "Interception"]) | a.pass_type_name.isin(["Recovery", "Interception"])
            | ((a.type_name == "Duel") & a.duel_outcome_name.astype("string").str.contains("Won|Success").fillna(False))].copy()
    sh = e[e.type_name == "Shot"].groupby(["match_id", "possession"]).agg(chutes=("index", "size"), xg=("shot_statsbomb_xg", "sum"),
                                                                       gols=("shot_outcome_name", lambda s: (s == "Goal").sum()))
    rec = rec.merge(sh, left_on=["match_id", "possession"], right_index=True, how="left").fillna({"chutes": 0, "xg": 0, "gols": 0})
    rec["terco_rec"] = pd.cut(rec.location_x_m, [-1, T1, T2, CAMPO_X + 1], labels=["defensivo", "médio", "último"])
    return rec


def chutes(e: pd.DataFrame) -> pd.DataFrame:
    s = e[e.type_name == "Shot"].copy()
    s["origem"] = s.play_pattern_name.map({"From Corner": "escanteio", "From Free Kick": "falta", "From Throw In": "lateral",
                                           "From Counter": "contra-ataque"}).fillna("jogada")
    s.loc[s.shot_type_name == "Penalty", "origem"] = "pênalti"
    s["resultado"] = s.shot_outcome_name.astype("string").map({"Goal": "gol", "Saved": "no alvo", "Saved to Post": "no alvo"}).fillna("errado")
    return s


def tabela_times(e: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por seleção com todas as métricas do Passo 04 (por jogo, salvo quando é %)."""
    j = jogos(e)
    t = tempo_por_terco(e)
    t["field_tilt"] = field_tilt(e)
    tm = tiros_de_meta(e)
    g = tm.groupby("team_name")
    t["tiros_meta_pj"] = g.size() / j
    t["tiros_meta_longos_pct"] = 100 * g.longo.mean()
    t["tiros_meta_posse_mantida_pct"] = 100 * g.mantida.mean()
    lg = tm[tm.longo].groupby("team_name")
    t["tiro_meta_longo_mantida_pct"] = 100 * lg.mantida.mean()
    t["tiro_meta_longo_chute_pct"] = 100 * lg.chute_na_posse.mean()
    p = construcao(e)
    for nome, sub in [("curtos", p[~p.longo]), ("longos", p[p.longo])]:
        gg = sub.groupby("team_name")
        t[f"constr_passes_{nome}_pj"] = gg.size() / j
        t[f"constr_passes_{nome}_certos_pct"] = 100 * gg.passe_certo.mean()
        t[f"constr_passes_{nome}_levou_meio_pct"] = 100 * gg.levou_ao_meio.mean()
    pr = e[(e.type_name == "Pass") & e.bola_rolando & ((e.dist_gol_m - e.dist_gol_fim_m) >= PROG_M)]
    t["prog15_pj"] = pr.groupby("team_name").size() / j
    t["prog15_certos_pct"] = 100 * pr.groupby("team_name").passe_certo.mean()
    pg = progressao(e)
    pc = pd.crosstab(pg.team_name, pg.resultado, normalize="index") * 100
    t = t.join(pc.add_prefix("prog_"))
    t["posses_meio_pj"] = pg.groupby("team_name").size() / j
    s = chutes(e)
    sg = s.groupby("team_name")
    t["chutes_pj"], t["xg_pj"] = sg.size() / j, sg.shot_statsbomb_xg.sum() / j
    t["xg_por_chute"] = sg.shot_statsbomb_xg.mean()
    t["gols"] = sg.resultado.apply(lambda r: (r == "gol").sum())
    t["chances_criadas_pj"] = e[e.pass_shot_assist | e.pass_goal_assist].groupby("team_name").size() / j
    t["grandes_chances_pj"] = s[s.shot_statsbomb_xg >= 0.2].groupby("team_name").size() / j
    sa = s.groupby("adversario")
    t["chutes_contra_pj"], t["xg_contra_pj"] = sa.size() / j, sa.shot_statsbomb_xg.sum() / j
    t["ppda"] = ppda(e)
    pz = e[e.type_name == "Pressure"]
    t["pressoes_pj"] = pz.groupby("team_name").size() / j
    t["pressoes_ultimo_terco_pct"] = 100 * pz.assign(u=pz.location_x_m > T2).groupby("team_name").u.mean()
    t["contrapressao_pj"] = pz[pz.counterpress].groupby("team_name").size() / j
    acd = e[e.type_name.isin(["Pressure", "Duel", "Interception", "Ball Recovery", "Foul Committed", "Block"])]
    t["altura_defesa_m"] = acd.groupby("team_name").location_x_m.mean()
    r = recuperacoes(e)
    rg = r.groupby("team_name")
    t["recuperacoes_pj"] = rg.size() / j
    t["recup_ultimo_terco_pj"] = r[r.terco_rec == "último"].groupby("team_name").size() / j
    t["recup_virou_chute_pct"] = 100 * rg.chutes.apply(lambda c: (c > 0).mean())
    t["recup_xg_pj"] = rg.xg.sum() / j
    cr = e[(e.type_name == "Pass") & e.pass_cross & e.bola_rolando]
    t["cruzamentos_contra_pj"] = cr.groupby("adversario").size() / j
    t["cruzamentos_contra_certos_pct"] = 100 * cr.groupby("adversario").passe_certo.mean()
    esc = e[e.pass_type_name == "Corner"]
    t["escanteios_pj"] = esc.groupby("team_name").size() / j
    t["escanteios_contra_pj"] = esc.groupby("adversario").size() / j
    bp = s[s.origem.isin(["escanteio", "falta", "lateral"])]
    for lado, col in [("favor", "team_name"), ("contra", "adversario")]:
        gb = bp.groupby(col)
        t[f"bp_chutes_{lado}_pj"], t[f"bp_xg_{lado}_pj"] = gb.size() / j, gb.shot_statsbomb_xg.sum() / j
        t[f"bp_gols_{lado}"] = gb.resultado.apply(lambda r: (r == "gol").sum())
    # escanteio que virou gol: alguma finalização da posse do escanteio terminou em gol
    pos_esc = esc[["match_id", "possession", "team_name", "adversario"]]
    gol_posse = s[s.resultado == "gol"].groupby(["match_id", "possession"]).size()
    chute_posse = s.groupby(["match_id", "possession"]).size()
    idx = pd.MultiIndex.from_frame(pos_esc[["match_id", "possession"]])
    pos_esc = pos_esc.assign(gol=gol_posse.reindex(idx).fillna(0).to_numpy() > 0, chute=chute_posse.reindex(idx).fillna(0).to_numpy() > 0)
    t["escanteios_gol_pct"] = 100 * pos_esc.groupby("team_name").gol.mean()
    t["escanteios_chute_pct"] = 100 * pos_esc.groupby("team_name").chute.mean()
    t["escanteios_defendidos_pct"] = 100 * (1 - pos_esc.groupby("adversario").gol.mean())
    t["escanteios_contra_sem_chute_pct"] = 100 * (1 - pos_esc.groupby("adversario").chute.mean())
    t["jogos"] = j
    return t.fillna({c: 0 for c in t.columns if c.startswith("prog_") or c.endswith("_pj") or c.startswith("bp_gols")})


# ------------------------------------------------------------------------------------------------ gráficos
def _campo(ax, metade=False):
    pitch = VerticalPitch(pitch_type="statsbomb", half=metade, line_color=LINHA, linewidth=1, pitch_color="white",
                          goal_type="box", pad_top=2, pad_bottom=2, pad_left=2, pad_right=2)
    pitch.draw(ax=ax)
    return pitch


def _leg(ax, itens, y=0.0, ncol=None):
    h = [Line2D([], [], marker=m, ls="" if m else "-", color=c, markerfacecolor=c, markersize=8, lw=2.5) for c, m, _ in itens]
    ax.legend(h, [t for *_, t in itens], loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol or len(itens), frameon=False,
              fontsize=9, handlelength=1.4, columnspacing=1)


def grafico_tiros_de_meta(e: pd.DataFrame, time: str, ax=None):
    """Para onde foram os tiros de meta: grade de zonas com 'posse mantida / total' (como na aula) e os pontos de destino."""
    tm = tiros_de_meta(e)
    tm = tm[tm.team_name == time]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 9))
    pitch = _campo(ax)
    xs, ys = [0, 18, 40, 60, 80, 120], [0, 26.67, 53.33, 80]
    n = len(tm)
    st = pitch.bin_statistic(tm.pass_end_location_x, tm.pass_end_location_y, statistic="count", bins=(xs, ys))
    pitch.heatmap(st, ax=ax, cmap=CMAP_TIME, edgecolor="white", alpha=0.55, vmin=0, vmax=max(st["statistic"].max(), 1), zorder=1)
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            z = tm[(tm.pass_end_location_x >= x0) & (tm.pass_end_location_x < x1) & (tm.pass_end_location_y >= y0) & (tm.pass_end_location_y < y1)]
            if len(z):
                pitch.annotate(f"{int(z.mantida.sum())}/{len(z)}", xy=((x0 + x1) / 2, (y0 + y1) / 2), ax=ax, ha="center", va="center",
                               fontsize=12, fontweight="bold", color="#202124", zorder=4)
    for ok, cor in [(True, VERDE), (False, VERMELHO)]:
        g = tm[tm.mantida == ok]
        pitch.scatter(g.pass_end_location_x, g.pass_end_location_y, ax=ax, s=18, color=cor, alpha=0.7, zorder=3)
    ax.set_title(f"{time}: destino dos {n} tiros de meta", fontsize=12, fontweight="bold")
    _leg(ax, [(VERDE, "o", "posse mantida"), (VERMELHO, "o", "posse perdida")])
    ax.text(0.5, -0.06, "Em cada zona: posses mantidas / tiros de meta que caíram ali. Cor mais forte = mais tiros de meta.",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#3c4043")
    return ax


def grafico_chutes(ax, s: pd.DataFrame, titulo: str):
    """Mapa de finalizações (meio campo): errado (vermelho), no alvo (celeste escuro), gol (dourado); tamanho = xG."""
    pitch = _campo(ax, metade=True)
    s = s[s.shot_type_name != "Penalty"]
    for res, cor in [("errado", VERMELHO), ("no alvo", CELESTE_ESCURO), ("gol", DOURADO)]:
        g = s[s.resultado == res]
        pitch.scatter(g.location_x, g.location_y, ax=ax, s=40 + 700 * g.shot_statsbomb_xg.fillna(0), color=cor, alpha=0.75,
                      edgecolors="white", linewidth=0.8, zorder=3)
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    _leg(ax, [(VERMELHO, "o", "errado (fora ou bloqueado)"), (CELESTE_ESCURO, "o", "no alvo"), (DOURADO, "o", "gol")], ncol=3)
    ax.text(0.5, -0.13, f"{len(s)} finalizações sem pênalti | xG {s.shot_statsbomb_xg.sum():.1f} | {int((s.resultado == 'gol').sum())} gols"
            .replace(".", ",") + " | tamanho do ponto = xG", transform=ax.transAxes, ha="center", fontsize=8.5, color="#3c4043")


def grafico_cruzamentos(ax, e: pd.DataFrame, time: str):
    cr = e[(e.type_name == "Pass") & e.pass_cross & e.bola_rolando & (e.adversario == time)]
    pitch = _campo(ax, metade=True)
    for ok, cor in [(False, VERMELHO), (True, VERDE)]:
        g = cr[cr.passe_certo == ok]
        pitch.lines(g.location_x, g.location_y, g.pass_end_location_x, g.pass_end_location_y, ax=ax, color=cor, lw=1.6, alpha=0.6,
                    comet=True, transparent=True, zorder=2)
    ax.set_title(f"Cruzamentos dos adversários contra {time}", fontsize=11, fontweight="bold")
    _leg(ax, [(VERDE, None, "chegou a um companheiro"), (VERMELHO, None, "não chegou")])
    ax.text(0.5, -0.13, f"{len(cr)} cruzamentos de bola rolando | {cr.passe_certo.mean():.0%} certos".replace(".", ","),
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#3c4043")


def grafico_pressao(ax, e: pd.DataFrame, time: str):
    """% das pressões do time em cada zona (orientado para o ataque do time)."""
    pz = e[(e.type_name == "Pressure") & (e.team_name == time)]
    pitch = _campo(ax)
    st = pitch.bin_statistic(pz.location_x, pz.location_y, statistic="count", bins=(6, 3), normalize=True)
    pitch.heatmap(st, ax=ax, cmap=CMAP_TIME, edgecolor="white", alpha=0.9)
    pitch.label_heatmap(st, ax=ax, str_format="{:.0%}", fontsize=11, color="#202124", ha="center", va="center", exclude_zeros=True)
    ax.set_title(f"{time}: onde pressiona ({len(pz)} pressões)", fontsize=11, fontweight="bold")
    ax.text(0.5, -0.05, "% das pressões em cada zona. Ataque para cima.", transform=ax.transAxes, ha="center", fontsize=8.5, color="#3c4043")


def barra_comparada(ax, valores: dict[str, pd.Series], categorias: list[str], cores: list[str], titulo: str):
    """Barras empilhadas horizontais (0-100%) para comparar o time com a média da competição."""
    for i, (rot, v) in enumerate(valores.items()):
        esq = 0
        for c, cor in zip(categorias, cores):
            x = float(v.get(c, 0))
            ax.barh(i, x, left=esq, color=cor, height=0.6, edgecolor="white", label=c if i == 0 else None)
            if x >= 6:
                ax.text(esq + x / 2, i, f"{x:.0f}%", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
            esq += x
    ax.set_yticks(range(len(valores)), list(valores)); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([])
    ax.spines[["top", "right", "bottom"]].set_visible(False); ax.grid(False)
    ax.set_title(titulo, loc="left", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.02), fontsize=9, handlelength=1.2)


# ------------------------------------------------------------------------------------------------ individual
MET_IND = {"passes_certos": ("Passes\ncertos", True), "chutes": ("Finalizações", True), "gols": ("Gols\n(sem pênalti)", True),
           "conducoes_prog": ("Conduções\nprogressivas", True), "perdas": ("Perdas\nde posse", False),
           "acoes_area": ("Ações para\na área", True), "dribles_certos": ("Dribles\ncertos", True), "xg": ("xG\n(sem pênalti)", True),
           "xa": ("xA\n(modelo)", True)}


def tabela_jogadores(e: pd.DataFrame, minutos: pd.DataFrame, minimo: float = 270) -> pd.DataFrame:
    """Por jogador na competição: totais e por 90 das métricas individuais; só quem jogou `minimo` minutos."""
    d = e[e.player_id.notna()]
    sp = d[(d.type_name == "Shot") & (d.shot_type_name != "Penalty")]
    g = pd.DataFrame({
        "passes_certos": d[(d.type_name == "Pass") & d.passe_certo].groupby("player_id").size(),
        "chutes": sp.groupby("player_id").size(),
        "gols": sp[sp.shot_outcome_name == "Goal"].groupby("player_id").size(),
        "conducoes_prog": d[(d.type_name == "Carry") & d.conducao_progressiva].groupby("player_id").size(),
        "perdas": d[d.type_name.isin(["Dispossessed", "Miscontrol"])].groupby("player_id").size(),
        "acoes_area": d[d.entrada_area & d.type_name.isin(["Pass", "Carry"])].groupby("player_id").size(),
        "dribles_certos": d[(d.type_name == "Dribble") & (d.dribble_outcome_name == "Complete")].groupby("player_id").size(),
        "xg": sp.groupby("player_id").shot_statsbomb_xg.sum(),
        "xa": d[d.type_name == "Pass"].groupby("player_id").xa_modelo.sum(),
    }).fillna(0)
    info = d.groupby("player_id").agg(nome=("jogador_apelido", "first"), nome_completo=("player_name", "first"), time=("team_name", "first"))
    info["nome"] = info.nome.astype(object).where(info.nome.notna(), info.nome_completo)
    mins = minutos.groupby("player_id").minutos.sum()
    g = g.join(info[["nome", "time"]]).join(mins.rename("minutos"))
    g = g[g.minutos >= minimo]
    for c in MET_IND:
        g[f"{c}_p90"] = g[c] / g.minutos * 90
    return g


def mapa_calor_tabela(t: pd.DataFrame, titulo: str, ref: pd.DataFrame, rotulo_ref: str = "jogadores com 270+ minutos na Copa"):
    """Tabela-mapa de calor: cada célula mostra o valor por 90; a cor é o percentil do jogador entre todos com os minutos mínimos
    (verde forte = dos melhores, vermelho = dos piores; em perdas de posse, menos é melhor)."""
    cols = list(MET_IND)
    pct = np.column_stack([ref[f"{c}_p90"].rank(pct=True).reindex(t.index) if MET_IND[c][1]
                           else 1 - ref[f"{c}_p90"].rank(pct=True).reindex(t.index) + 1 / len(ref) for c in cols])
    fig, ax = plt.subplots(figsize=(14, 0.42 * len(t) + 1.8))
    ax.imshow(pct, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i, (_, r) in enumerate(t.iterrows()):
        for k, c in enumerate(cols):
            ax.text(k, i, f"{r[f'{c}_p90']:.2f}".replace(".", ","), ha="center", va="center", fontsize=9, color="#202124")
    ax.set_xticks(range(len(cols)), [MET_IND[c][0] + (" (menos\né melhor)" if not MET_IND[c][1] else "") for c in cols], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)), [f"{r.nome} ({r.time}, {r.minutos:.0f} min)" for _, r in t.iterrows()], fontsize=9)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(t)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.grid(which="major", visible=False); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(titulo, fontsize=13, fontweight="bold", loc="left", pad=48)
    fig.text(0.01, 0.01, f"Números = por 90 minutos. Cor = percentil entre os {len(ref)} {rotulo_ref}: "
             "verde = entre os melhores, amarelo = no meio, vermelho = entre os piores. Dados: StatsBomb Open Data.",
             fontsize=8.5, color="#3c4043")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def mapa_calor_jogador(e: pd.DataFrame, player_id: float, titulo: str):
    """Onde o jogador faz as ações com bola (passe, condução, drible, chute, recepção): % por zona. Ataque para cima."""
    a = e[(e.player_id == player_id) & e.type_name.isin(list(COM_BOLA))]
    fig, ax = plt.subplots(figsize=(6.5, 9))
    pitch = _campo(ax)
    st = pitch.bin_statistic(a.location_x, a.location_y, statistic="count", bins=(6, 4), normalize=True)
    pitch.heatmap(st, ax=ax, cmap=CMAP_TIME, edgecolor="white", alpha=0.9)
    pitch.label_heatmap(st, ax=ax, str_format="{:.0%}", fontsize=11, color="#202124", ha="center", va="center", exclude_zeros=True)
    ax.set_title(titulo, fontsize=12, fontweight="bold")
    ax.text(0.5, -0.04, f"{len(a)} ações com bola | % das ações em cada zona | ataque para cima", transform=ax.transAxes,
            ha="center", fontsize=8.5, color="#3c4043")
    return fig


# ------------------------------------------------------------------------------------------------ transições e defesa
JOGO_ABERTO = {"Regular Play", "From Counter"}


def posses(e: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por posse: time, início, padrão, se chegou ao último terço (e quando), se terminou em chute (e quando)."""
    b = e[e.do_time_da_posse & e.type_name.isin(list(COM_BOLA))]
    g = e.groupby(["match_id", "possession"])
    P = g.agg(time=("possession_team_name", "first"), periodo=("period", "first"), ini=("timestamp_s", "min"),
              padrao=("play_pattern_name", "first")).reset_index()
    fin = b[b.bx > T2].groupby(["match_id", "possession"]).timestamp_s.min().rename("t_ultimo")
    meio = b[b.bx >= T1].groupby(["match_id", "possession"]).timestamp_s.min().rename("t_meio")
    sh = e[e.type_name == "Shot"].groupby(["match_id", "possession"]).agg(t_chute=("timestamp_s", "min"), xg=("shot_statsbomb_xg", "sum"))
    bx0 = b.groupby(["match_id", "possession"]).bx.first().rename("bx_ini")
    P = P.join(fin, on=["match_id", "possession"]).join(meio, on=["match_id", "possession"]).join(sh, on=["match_id", "possession"]) \
         .join(bx0, on=["match_id", "possession"])
    P = P.sort_values(["match_id", "possession"]).reset_index(drop=True)
    for k, suf in [(-1, "prox"), (1, "ant")]:          # prox = posse seguinte, ant = posse anterior
        sh_ = P.groupby("match_id").shift(k)
        P[f"time_{suf}"], P[f"ini_{suf}"], P[f"periodo_{suf}"] = sh_.time, sh_.ini, sh_.periodo
    # avanço nos primeiros 10 s: maior bx do time com a posse até 10 s depois do início
    b2 = b.merge(P[["match_id", "possession", "ini"]], on=["match_id", "possession"])
    av = b2[b2.timestamp_s - b2.ini <= 10].groupby(["match_id", "possession"]).bx.max().rename("bx_10s")
    P = P.join(av, on=["match_id", "possession"])
    pz = e[(e.type_name == "Pressure") & ~e.do_time_da_posse].merge(P[["match_id", "possession", "ini"]], on=["match_id", "possession"])
    P = P.join(pz[pz.timestamp_s - pz.ini <= 5].groupby(["match_id", "possession"]).size().rename("pressoes_5s"), on=["match_id", "possession"])
    P["pressoes_5s"] = P.pressoes_5s.fillna(0)
    return P


def transicoes(e: pd.DataFrame) -> pd.DataFrame:
    """Por seleção: pressão pós-perda, transição defensiva, transição ofensiva e organização defensiva (todas em %)."""
    P = posses(e)
    # perda = a posse seguinte é do adversário e começa em jogo aberto (ele roubou a bola; não conta lateral, tiro de meta etc.)
    y = P[(P.time_ant.notna()) & (P.time_ant != P.time) & P.padrao.isin(JOGO_ABERTO) & (P.periodo_ant == P.periodo)].copy()
    y["perdeu"] = y.time_ant
    y["contra_5s"] = y.pressoes_5s > 0
    y["recuperou_5s"] = (y.time_prox == y.perdeu) & (y.ini_prox - y.ini <= 5) & (y.periodo_prox == y.periodo)
    y["recuperou_10s"] = (y.time_prox == y.perdeu) & (y.ini_prox - y.ini <= 10) & (y.periodo_prox == y.periodo)
    y["adv_ultimo_10s"] = (y.t_ultimo - y.ini) <= 10
    y["adv_chute_15s"] = (y.t_chute - y.ini) <= 15
    gp = y.groupby("perdeu")
    t = pd.DataFrame({"perdas_aberto_pj": gp.size(), "pos_perda_pressao_5s_pct": 100 * gp.contra_5s.mean(),
                      "pos_perda_recupera_5s_pct": 100 * gp.recuperou_5s.mean(), "pos_perda_recupera_10s_pct": 100 * gp.recuperou_10s.mean(),
                      "trans_def_adv_ultimo_10s_pct": 100 * gp.adv_ultimo_10s.mean(), "trans_def_adv_chute_15s_pct": 100 * gp.adv_chute_15s.mean()})
    # transição ofensiva: a mesma tabela vista por quem roubou
    y["chegou_ultimo_10s"] = y.adv_ultimo_10s
    y["chute_15s"] = y.adv_chute_15s
    y["metros_10s"] = (y.bx_10s - y.bx_ini).clip(lower=0)
    gr = y.groupby("time")
    t["roubadas_aberto_pj"] = gr.size()
    t["trans_of_ultimo_10s_pct"] = 100 * gr.chegou_ultimo_10s.mean()
    t["trans_of_chute_15s_pct"] = 100 * gr.chute_15s.mean()
    t["trans_of_metros_10s"] = gr.metros_10s.mean()
    # organização defensiva: todas as posses do adversário (exceto saída de bola) e até onde ele chegou
    o = P[(P.padrao != "From Kick Off")].copy()
    o["adversario"] = o.match_id.map(e.groupby("match_id").team_name.agg(lambda s: list(s.dropna().unique())))
    o["defende"] = [next((x for x in l if x != tm), None) for l, tm in zip(o.adversario, o.time)]
    go = o.groupby("defende")
    t["org_adv_posses_pj"] = go.size()
    t["org_adv_chegou_meio_pct"] = 100 * go.t_meio.apply(lambda s: s.notna().mean())
    t["org_adv_chegou_ultimo_pct"] = 100 * go.t_ultimo.apply(lambda s: s.notna().mean())
    t["org_adv_chute_pct"] = 100 * go.t_chute.apply(lambda s: s.notna().mean())
    j = jogos(e)
    for c in ["perdas_aberto_pj", "roubadas_aberto_pj", "org_adv_posses_pj"]:
        t[c] = t[c] / j
    return t


def grafico_acoes_defensivas(ax, e: pd.DataFrame, time: str):
    """Onde o time desarma, intercepta, recupera e bloqueia (% por zona), orientado para o ataque do time."""
    d = e[(e.team_name == time) & (((e.type_name == "Duel") & (e.duel_type_name == "Tackle"))
                                   | e.type_name.isin(["Interception", "Ball Recovery", "Block", "Clearance"]))]
    pitch = _campo(ax)
    st = pitch.bin_statistic(d.location_x, d.location_y, statistic="count", bins=(6, 3), normalize=True)
    pitch.heatmap(st, ax=ax, cmap=CMAP_TIME, edgecolor="white", alpha=0.9)
    pitch.label_heatmap(st, ax=ax, str_format="{:.0%}", fontsize=11, color="#202124", ha="center", va="center", exclude_zeros=True)
    ax.set_title(f"{time}: onde recupera a bola ({len(d)} ações)", fontsize=11, fontweight="bold")
    ax.text(0.5, -0.05, "Desarmes, interceptações, recuperações, bloqueios e cortes. % por zona. Ataque para cima.",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#3c4043")


# ------------------------------------------------------------------------------------------------ ritmo do jogador
RITMO = {"acoes_p90": ("Ações com bola\npor 90", True), "passes_p90": ("Passes\npor 90", True),
         "pressoes_p90": ("Pressões\npor 90", True), "tempo_bola_s": ("Tempo com a bola\n(s; menos = mais rápido)", False)}


def ritmo(e: pd.DataFrame, minutos: pd.DataFrame, time: str, minimo: float = 270) -> pd.DataFrame:
    """Ritmo de cada jogador do time: volume com bola, passes, pressões e o tempo do domínio até soltar a bola."""
    d = e[e.team_name == time]
    rel = d[d.type_name.isin(["Ball Receipt*", "Pass", "Shot", "Dispossessed", "Miscontrol"])].copy()
    ant = rel.groupby(["match_id", "possession"]).shift(1)
    solta = (rel.type_name != "Ball Receipt*") & (ant.type_name == "Ball Receipt*") & (ant.player_id == rel.player_id)
    rel["tempo_bola"] = (rel.timestamp_s - ant.timestamp_s).where(solta & (rel.timestamp_s - ant.timestamp_s).between(0, 20))
    mins = minutos.groupby("player_id").minutos.sum()
    r = pd.DataFrame({"acoes": d[d.type_name.isin(list(COM_BOLA))].groupby("player_id").size(),
                      "passes": d[d.type_name == "Pass"].groupby("player_id").size(),
                      "pressoes": d[d.type_name == "Pressure"].groupby("player_id").size(),
                      "tempo_bola_s": rel.groupby("player_id").tempo_bola.mean()}).join(mins.rename("minutos"), how="inner")
    goleiros = d[d.type_name == "Goal Keeper"].player_id.unique()
    r = r[(r.minutos >= minimo) & ~r.index.isin(goleiros)].fillna({"pressoes": 0})
    for c in ["acoes", "passes", "pressoes"]:
        r[f"{c}_p90"] = r[c] / r.minutos * 90
    nomes = d.groupby("player_id").agg(nome=("jogador_apelido", "first"), completo=("player_name", "first"))
    r["nome"] = nomes.nome.astype(object).where(nomes.nome.notna(), nomes.completo).reindex(r.index)
    return r.sort_values("minutos", ascending=False)


def grafico_ritmo(r: pd.DataFrame, time: str):
    """Tabela colorida: cada célula = valor do jogador; cor = acima (celeste) ou abaixo (cinza) da média do time, em desvios."""
    from matplotlib.colors import LinearSegmentedColormap as LSC
    cmap = LSC.from_list("ritmo", ["#7f7f7f", "#d9d9d9", "#ffffff", "#bcd9f2", CELESTE_ESCURO])
    cols = list(RITMO)
    media = {c: np.average(r[c], weights=r.minutos) for c in cols}
    z = np.column_stack([((r[c] - media[c]) / r[c].std()) * (1 if RITMO[c][1] else -1) for c in cols])
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(r) + 2.2))
    ax.imshow(z, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    for i, (_, l) in enumerate(r.iterrows()):
        for k, c in enumerate(cols):
            ax.text(k, i, f"{l[c]:.1f}".replace(".", ","), ha="center", va="center", fontsize=10, color="#202124")
    ax.set_xticks(range(len(cols)), [RITMO[c][0] + f"\nmédia do time: {media[c]:.1f}".replace(".", ",") for c in cols], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(r)), [f"{l.nome} ({l.minutos:.0f} min)" for _, l in r.iterrows()], fontsize=9.5)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(r)), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.grid(which="major", visible=False); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Ritmo dos jogadores da {time}: acima ou abaixo da média do próprio time", fontsize=12, fontweight="bold", loc="left", pad=62)
    fig.legend(handles=[Patch(color=CELESTE_ESCURO, label="acima da média do time"), Patch(color="#ffffff", ec="#9aa0a6", label="na média"),
                        Patch(color="#7f7f7f", label="abaixo da média do time")], loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.text(0.5, 0.045, "Média do time ponderada pelos minutos. Em tempo com a bola, menos tempo = ritmo mais rápido (fica celeste).",
             ha="center", fontsize=8.5, color="#3c4043")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig, media
