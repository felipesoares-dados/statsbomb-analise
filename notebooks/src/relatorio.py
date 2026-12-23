"""Relatório ofensivo com mapas de campo (StatsBomb Open Data): passes, finalizações, dribles, conduções,
perdas de posse, mapa posicional e rede de passes, para um jogador ou para o time, num jogo ou na competição.

Uso no notebook (kernel machine_learning, que tem mplsoccer e ipywidgets):
    from src.relatorio import painel
    painel()

Ou direto, sem botões:
    ev = carregar_eventos(43, 106)                       # Copa do Mundo 2022
    fig, tab = relatorio(ev, time="Brazil", jogador_id=4320)
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mplsoccer import VerticalPitch

from .config import CONSUMO, LIMPOS, R, REF

# cores: azul = principal, laranja = destaque (progressivo), cinza = referência / errado
AZUL, LARANJA, CINZA = "#1a73e8", "#e8710a", "#9aa0a6"
VERDE, VERMELHO, ROXO = "#188038", "#d93025", "#7b1fa2"
LINHA = "#5f6368"
SAIDA = R / "relatorios_statsbomb"
LOGO = REF / "imagens" / "statsbomb_logo.png"

PAINEIS = ["Rede de passes", "Passes", "Finalizações", "Dribles", "Conduções", "Perdas de posse", "Mapa posicional"]

COLUNAS = ["match_id", "competition_id", "season_id", "type_name", "team_name", "player_id", "player_name", "jogador_apelido",
           "minute", "period", "location_x", "location_y", "pass_end_location_x", "pass_end_location_y", "pass_recipient_id",
           "pass_outcome_name", "pass_type_name", "passe_certo", "passe_progressivo", "pass_shot_assist", "pass_goal_assist",
           "carry_end_location_x", "carry_end_location_y", "conducao_progressiva", "shot_outcome_name", "shot_statsbomb_xg",
           "shot_type_name", "dribble_outcome_name", "xa_modelo", "entrada_area"]


# ----------------------------------------------------------------------------------------------- dados
@lru_cache(maxsize=1)
def catalogo() -> pd.DataFrame:
    """Competições e temporadas que têm eventos, com o rótulo usado no menu."""
    c = pd.read_parquet(LIMPOS / "competicoes.parquet")
    p = pd.read_parquet(LIMPOS / "partidas.parquet", columns=["competition_id", "season_id", "match_id"])
    n = p.groupby(["competition_id", "season_id"]).match_id.nunique().rename("jogos").reset_index()
    c = c.merge(n, on=["competition_id", "season_id"])
    existe = {f.stem for f in (CONSUMO / "eventos").glob("*.parquet")}
    c = c[(c.competition_id.astype(str) + "_" + c.season_id.astype(str)).isin(existe)].copy()
    genero = c.competition_gender.map({"male": "masc.", "female": "fem."}).fillna("")
    c["rotulo"] = (c.country_name.astype(str) + " | " + c.competition_name.astype(str) + " " + c.season_name.astype(str)
                   + " (" + genero + ", " + c.jogos.astype(str) + " jogos)")
    return c.sort_values(["country_name", "competition_name", "season_name"]).reset_index(drop=True)


@lru_cache(maxsize=3)
def carregar_eventos(competition_id: int, season_id: int) -> pd.DataFrame:
    """Eventos de uma competição-temporada, só as colunas do relatório."""
    e = pd.read_parquet(CONSUMO / "eventos" / f"{competition_id}_{season_id}.parquet", columns=COLUNAS)
    for c in ["passe_certo", "passe_progressivo", "conducao_progressiva", "pass_shot_assist", "pass_goal_assist", "entrada_area"]:
        e[c] = e[c].astype("boolean").fillna(False).astype(bool)
    for c in ["type_name", "team_name", "player_name", "jogador_apelido"]:
        e[c] = e[c].astype("string")
    return e


@lru_cache(maxsize=3)
def carregar_partidas(competition_id: int, season_id: int) -> pd.DataFrame:
    p = pd.read_parquet(LIMPOS / "partidas.parquet",
                        filters=[("competition_id", "==", competition_id), ("season_id", "==", season_id)])
    p["rotulo"] = (pd.to_datetime(p.match_date).dt.strftime("%d/%m/%Y") + "  " + p.home_team_name.astype(str) + " "
                   + p.home_score.astype(str) + " x " + p.away_score.astype(str) + " " + p.away_team_name.astype(str))
    return p.sort_values("match_date").reset_index(drop=True)


@lru_cache(maxsize=3)
def carregar_minutos(competition_id: int, season_id: int) -> pd.DataFrame:
    return pd.read_parquet(CONSUMO / "jogador_partida.parquet", columns=["match_id", "team_id", "player_id", "minutos"],
                           filters=[("competition_id", "==", competition_id), ("season_id", "==", season_id)])


def nome_curto(nome: str, apelido=None) -> str:
    """Apelido quando existe (Neymar), senão primeiro + último nome."""
    if isinstance(apelido, str) and apelido.strip():
        return apelido
    partes = str(nome).split()
    return partes[0] if len(partes) == 1 else f"{partes[0]} {partes[-1]}"


def arquivo_seguro(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", t).strip("_")[:120]


# ----------------------------------------------------------------------------------------------- recorte
def recortar(ev: pd.DataFrame, time: str, jogador_id: float | None = None, match_id: int | None = None) -> dict:
    """Separa os eventos do recorte: do time (e do jogador, se houver), num jogo ou em todos."""
    t = ev[ev.team_name == time]
    if match_id is not None:
        t = t[t.match_id == match_id]
    j = t[t.player_id == jogador_id] if jogador_id is not None else t
    passes = j[j.type_name == "Pass"]
    passes = passes[passes.pass_type_name.isna() | ~passes.pass_type_name.isin(["Throw-in", "Corner", "Free Kick", "Kick Off", "Goal Kick"])]
    return {
        "time": t, "eventos": j, "passes": passes,
        "recebidos": t[(t.type_name == "Pass") & t.passe_certo & (t.pass_recipient_id == jogador_id)] if jogador_id is not None else None,
        "chutes": j[(j.type_name == "Shot") & (j.shot_type_name != "Penalty")],
        "penaltis": j[(j.type_name == "Shot") & (j.shot_type_name == "Penalty")],
        "dribles": j[j.type_name == "Dribble"],
        "conducoes": j[j.type_name == "Carry"],
        "perdas": j[j.type_name.isin(["Dispossessed", "Miscontrol"])],
        "acoes": j[j.location_x.notna() & ~j.type_name.isin(["Ball Receipt*", "Pressure", "Substitution", "Starting XI"])],
        "jogos": t.match_id.nunique(),
    }


def tabela_numeros(r: dict, minutos: float | None) -> pd.DataFrame:
    """Totais, por 90 e percentuais do recorte."""
    p, c, d, k = r["passes"], r["chutes"], r["dribles"], r["conducoes"]
    gols = int((c.shot_outcome_name == "Goal").sum()) + int((r["penaltis"].shot_outcome_name == "Goal").sum())
    linhas = [
        ("Passes (sem bola parada)", len(p), p.passe_certo.mean() if len(p) else np.nan, "% certos"),
        ("Passes progressivos", int(p.passe_progressivo.sum()), p[p.passe_progressivo].passe_certo.mean() if p.passe_progressivo.any() else np.nan, "% certos"),
        ("Passes para chute", int(p.pass_shot_assist.sum() + p.pass_goal_assist.sum()), np.nan, ""),
        ("Assistências", int(p.pass_goal_assist.sum()), np.nan, ""),
        ("xA (modelo do Passo 01)", round(float(p.xa_modelo.fillna(0).sum()), 2), np.nan, ""),
        ("Chutes (sem pênalti)", len(c), (c.shot_outcome_name.isin(["Goal", "Saved", "Saved to Post"])).mean() if len(c) else np.nan, "% no alvo"),
        ("Gols (com pênalti)", gols, np.nan, ""),
        ("xG sem pênalti", round(float(c.shot_statsbomb_xg.sum()), 2), np.nan, ""),
        ("Dribles", len(d), (d.dribble_outcome_name == "Complete").mean() if len(d) else np.nan, "% certos"),
        ("Conduções", len(k), k.conducao_progressiva.mean() if len(k) else np.nan, "% progressivas"),
        ("Perdas de posse", len(r["perdas"]), np.nan, ""),
    ]
    t = pd.DataFrame(linhas, columns=["métrica", "total", "pct", "o que é o %"])
    t["por 90"] = (t.total / minutos * 90).round(2) if minutos else np.nan
    t["%"] = (100 * t.pct).round(1)
    return t[["métrica", "total", "por 90", "%", "o que é o %"]]


# ----------------------------------------------------------------------------------------------- painéis
def _campo(ax, metade=False):
    pitch = VerticalPitch(pitch_type="statsbomb", half=metade, line_color=LINHA, linewidth=1, pitch_color="white",
                          goal_type="box", pad_top=2, pad_bottom=2, pad_left=2, pad_right=2)
    pitch.draw(ax=ax)
    return pitch


def _legenda(ax, itens, ncol=None):
    h = [Line2D([], [], marker=m, linestyle="" if m else "-", color=c, markerfacecolor=c if f else "white",
                markeredgecolor=c, markersize=7, linewidth=2) for c, m, f, _ in itens]
    ax.legend(h, [t for *_, t in itens], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol or len(itens),
              frameon=False, fontsize=8, handlelength=1.2, columnspacing=0.8)


def _rodape(ax, texto):
    ax.text(0.5, -0.11, texto, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color="#3c4043")


def painel_passes(ax, r):
    pitch = _campo(ax)
    p = r["passes"]
    muitos = len(p) > 2500
    errados, certos = p[~p.passe_certo], p[p.passe_certo & ~p.passe_progressivo]
    prog = p[p.passe_certo & p.passe_progressivo]
    if not muitos:
        for g, cor, a, w in [(errados, CINZA, 0.35, 0.8), (certos, AZUL, 0.35, 0.9)]:
            pitch.lines(g.location_x, g.location_y, g.pass_end_location_x, g.pass_end_location_y, ax=ax, color=cor,
                        alpha=a, lw=w, comet=True, transparent=True)
    pitch.lines(prog.location_x, prog.location_y, prog.pass_end_location_x, prog.pass_end_location_y, ax=ax,
                color=LARANJA, alpha=0.8 if not muitos else 0.25, lw=1.4 if not muitos else 0.7, comet=True, transparent=True)
    ax.set_title("Passes" + (" (só progressivos certos)" if muitos else ""), fontsize=11, fontweight="bold")
    _legenda(ax, [(LARANJA, None, True, "progressivo certo")] if muitos else
             [(AZUL, None, True, "certo"), (LARANJA, None, True, "progressivo certo"), (CINZA, None, True, "errado")])
    txt = f"{len(p)} passes | {p.passe_certo.mean():.0%} certos | {len(prog)} progressivos certos" if len(p) else "sem passes"
    if r["recebidos"] is not None:
        txt += f" | {len(r['recebidos'])} recebidos"
    _rodape(ax, txt)


def painel_finalizacoes(ax, r):
    pitch = _campo(ax)
    c = r["chutes"]
    grupos = [("Goal", VERDE, True, "gol"), ("Saved", AZUL, True, "defendido"), ("Off T", CINZA, True, "para fora"),
              ("Blocked", CINZA, False, "bloqueado")]
    mapa = {"Saved to Post": "Saved", "Post": "Off T", "Wayward": "Off T", "Saved Off Target": "Off T"}
    res = c.shot_outcome_name.astype("string").replace(mapa)
    for chave, cor, cheio, _ in grupos:
        g = c[res == chave]
        pitch.scatter(g.location_x, g.location_y, s=60 + 900 * g.shot_statsbomb_xg.fillna(0), ax=ax,
                      color=cor if cheio else "white", edgecolors=cor if not cheio else "white", linewidth=1.2,
                      alpha=0.85, zorder=3)
    ax.set_title("Finalizações (tamanho = xG)", fontsize=11, fontweight="bold")
    _legenda(ax, [(cor, "o", cheio, t) for _, cor, cheio, t in grupos])
    gols = int((res == "Goal").sum())
    pen = r["penaltis"]
    txt = f"{len(c)} chutes | {gols} gol(s) | xG {c.shot_statsbomb_xg.sum():.2f}".replace(".", ",")
    if len(pen):
        txt += f"\npênaltis fora do mapa: {int((pen.shot_outcome_name == 'Goal').sum())} gol(s) em {len(pen)}"
    _rodape(ax, txt)


def painel_dribles(ax, r):
    pitch = _campo(ax)
    d = r["dribles"]
    ok = d.dribble_outcome_name == "Complete"
    pitch.scatter(d[~ok].location_x, d[~ok].location_y, ax=ax, s=45, color=CINZA, edgecolors="white", linewidth=0.8, zorder=3)
    pitch.scatter(d[ok].location_x, d[ok].location_y, ax=ax, s=45, color=AZUL, edgecolors="white", linewidth=0.8, zorder=4)
    ax.set_title("Dribles", fontsize=11, fontweight="bold")
    _legenda(ax, [(AZUL, "o", True, "certo"), (CINZA, "o", True, "errado")])
    _rodape(ax, f"{len(d)} dribles | {ok.mean():.0%} certos" if len(d) else "sem dribles")


def painel_conducoes(ax, r):
    pitch = _campo(ax)
    k = r["conducoes"]
    k = k[k.carry_end_location_x.notna()]
    comp = np.hypot(k.carry_end_location_x - k.location_x, k.carry_end_location_y - k.location_y)
    k = k[comp >= 3]                                         # conduções de menos de 3 jardas são só domínio
    prog = k.conducao_progressiva
    pitch.lines(k[~prog].location_x, k[~prog].location_y, k[~prog].carry_end_location_x, k[~prog].carry_end_location_y,
                ax=ax, color=AZUL, alpha=0.25, lw=0.9, comet=True, transparent=True)
    pitch.lines(k[prog].location_x, k[prog].location_y, k[prog].carry_end_location_x, k[prog].carry_end_location_y,
                ax=ax, color=LARANJA, alpha=0.85, lw=1.6, comet=True, transparent=True)
    ax.set_title("Conduções (3+ jardas)", fontsize=11, fontweight="bold")
    _legenda(ax, [(AZUL, None, True, "condução"), (LARANJA, None, True, "progressiva")])
    _rodape(ax, f"{len(k)} conduções | {int(prog.sum())} progressivas ({prog.mean():.0%})" if len(k) else "sem conduções")


def painel_perdas(ax, r):
    pitch = _campo(ax)
    p = r["perdas"]
    for tipo, cor, rot in [("Dispossessed", VERMELHO, "desarmado"), ("Miscontrol", ROXO, "domínio errado")]:
        g = p[p.type_name == tipo]
        pitch.scatter(g.location_x, g.location_y, ax=ax, s=45, color=cor, edgecolors="white", linewidth=0.8, zorder=3)
    ax.set_title("Perdas de posse", fontsize=11, fontweight="bold")
    _legenda(ax, [(VERMELHO, "o", True, "desarmado"), (ROXO, "o", True, "domínio errado")])
    n1, n2 = (p.type_name == "Dispossessed").sum(), (p.type_name == "Miscontrol").sum()
    _rodape(ax, f"{len(p)} perdas | {n1} desarmado | {n2} domínio errado\n(drible errado fica no mapa de dribles)")


def painel_posicional(ax, r):
    pitch = _campo(ax)
    a = r["acoes"]
    if len(a):
        st = pitch.bin_statistic(a.location_x, a.location_y, statistic="count", bins=(6, 4), normalize=True)
        pitch.heatmap(st, ax=ax, cmap="Greys", edgecolor="white", alpha=0.75, vmin=0, vmax=max(0.2, st["statistic"].max()))
        topo = st["statistic"].max()
        for (cx, cy, v) in zip(st["cx"].ravel(), st["cy"].ravel(), st["statistic"].ravel()):
            ax.text(cy, cx, f"{100 * v:.0f}%", ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if v > 0.55 * max(0.2, topo) else "#3c4043", zorder=5)
    ax.set_title("Mapa posicional | % das ações com bola", fontsize=11, fontweight="bold")
    _rodape(ax, f"{len(a)} ações com bola (passes, conduções, chutes, dribles, desarmes...)")


def painel_rede(ax, r, minutos: pd.DataFrame, nomes: dict, destaque=None):
    """Rede de passes do time: os 11 com mais minutos no recorte; posição = média de onde passa e recebe."""
    pitch = _campo(ax)
    t = r["time"]
    top = minutos.groupby("player_id").minutos.sum().nlargest(11).index
    p = t[(t.type_name == "Pass") & t.passe_certo & t.player_id.isin(top) & t.pass_recipient_id.isin(top)]
    if p.empty:
        ax.set_title("Rede de passes", fontsize=11, fontweight="bold"); _rodape(ax, "sem passes"); return
    sai = p[["player_id", "location_x", "location_y"]]
    chega = p[["pass_recipient_id", "pass_end_location_x", "pass_end_location_y"]].set_axis(sai.columns, axis=1)
    pos = pd.concat([sai, chega]).groupby("player_id").agg(x=("location_x", "mean"), y=("location_y", "mean"))
    pos["n"] = sai.groupby("player_id").size().reindex(pos.index).fillna(0)
    par = p.assign(a=np.minimum(p.player_id, p.pass_recipient_id), b=np.maximum(p.player_id, p.pass_recipient_id))
    par = par.groupby(["a", "b"]).size().rename("n").reset_index()
    corte = max(3, int(round(par.n.quantile(0.6))))
    par = par[par.n >= corte]
    for _, e in par.iterrows():
        a, b = pos.loc[e.a], pos.loc[e.b]
        pitch.lines(a.x, a.y, b.x, b.y, ax=ax, color=AZUL, alpha=0.25 + 0.6 * e.n / par.n.max(),
                    lw=1 + 6 * e.n / par.n.max(), zorder=2)
    cor = [LARANJA if i == destaque else AZUL for i in pos.index]
    pitch.scatter(pos.x, pos.y, s=150 + 900 * pos.n / pos.n.max(), ax=ax, color=cor, edgecolors="white", linewidth=1.5, zorder=3)
    for i, lin in pos.iterrows():
        pitch.annotate(nomes.get(i, str(i)), (lin.x - 4.5, lin.y), ax=ax, ha="center", va="center", fontsize=7.5,
                       color="#202124", zorder=4, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_title("Rede de passes do time (11 com mais minutos)", fontsize=11, fontweight="bold")
    _rodape(ax, f"linha = {corte}+ passes certos entre a dupla\nbolinha = passes dados"
            + (" | laranja = jogador escolhido" if destaque is not None else ""))


# ----------------------------------------------------------------------------------------------- relatório
def relatorio(ev: pd.DataFrame, time: str, jogador_id: float | None = None, match_id: int | None = None,
              paineis: list[str] | None = None, titulo_competicao: str = ""):
    """Monta a figura e a tabela de números. Devolve (fig, tabela)."""
    paineis = [p for p in (paineis or PAINEIS) if p in PAINEIS]
    r = recortar(ev, time, jogador_id, match_id)
    comp, temp = int(ev.competition_id.iloc[0]), int(ev.season_id.iloc[0])
    mins = carregar_minutos(comp, temp)
    mins = mins[mins.match_id.isin(r["time"].match_id.unique()) & mins.player_id.isin(r["time"].player_id.dropna().unique())]
    nomes = (r["time"].dropna(subset=["player_id"]).drop_duplicates("player_id").set_index("player_id")
             .apply(lambda l: nome_curto(l.player_name, l.jogador_apelido), axis=1).to_dict())
    minutos = float(mins[mins.player_id == jogador_id].minutos.sum()) if jogador_id is not None else None
    tabela = tabela_numeros(r, minutos if jogador_id is not None else None)

    n = len(paineis)
    ncol = 4 if n in (7, 8) else min(3, n)
    nlin = int(np.ceil(n / ncol))
    altura = 7.6 * nlin + 2.0
    fig, axs = plt.subplots(nlin, ncol, figsize=(5.4 * ncol, altura), squeeze=False)
    fig.subplots_adjust(left=0.03, right=0.97, top=1 - 1.05 / altura, bottom=1.45 / altura, hspace=0.36, wspace=0.12)
    for ax, nome in zip(axs.flat, paineis):
        {"Rede de passes": lambda a: painel_rede(a, r, mins, nomes, jogador_id),
         "Passes": lambda a: painel_passes(a, r), "Finalizações": lambda a: painel_finalizacoes(a, r),
         "Dribles": lambda a: painel_dribles(a, r), "Conduções": lambda a: painel_conducoes(a, r),
         "Perdas de posse": lambda a: painel_perdas(a, r), "Mapa posicional": lambda a: painel_posicional(a, r)}[nome](ax)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")

    quem = nomes.get(jogador_id, "") if jogador_id is not None else "Time inteiro"
    nome_completo = r["eventos"].player_name.dropna().iloc[0] if jogador_id is not None and len(r["eventos"]) else quem
    jogo = "Todos os jogos" if match_id is None else carregar_partidas(comp, temp).set_index("match_id").rotulo.get(match_id, "")
    fig.suptitle(f"{nome_completo} | {time} | {titulo_competicao}", fontsize=15, fontweight="bold", y=1 - 0.25 / altura)
    sub = f"{jogo} | {r['jogos']} jogo(s)"
    if minutos:
        sub += f" | {minutos:.0f} minutos"
    sub += " | o time ataca para cima em todos os mapas"
    fig.text(0.5, 1 - 0.6 / altura, sub, ha="center", fontsize=10, color="#3c4043")
    fig.text(0.01, 0.12 / altura, "Dados: StatsBomb Open Data. Passe progressivo e condução progressiva: definição do projeto (README).",
             fontsize=8, color="#5f6368")
    if LOGO.exists():
        logo = plt.imread(LOGO)
        lax = fig.add_axes([0.82, 0.05 / altura, 0.16, 0.38 / altura])
        lax.imshow(logo); lax.axis("off")
    return fig, tabela


def salvar(fig, titulo: str):
    SAIDA.mkdir(parents=True, exist_ok=True)
    caminho = SAIDA / f"relatorio_{arquivo_seguro(titulo)}.png"
    fig.savefig(caminho, dpi=150, bbox_inches="tight", facecolor="white")
    return caminho


# ----------------------------------------------------------------------------------------------- painel com botões
def painel():
    """Escolha liga, temporada, jogo, time e jogador; marque os mapas e gere o relatório."""
    import ipywidgets as w
    from IPython.display import display

    cat = catalogo()
    estilo = {"description_width": "90px"}
    liga = w.Dropdown(options=[(r.rotulo, (int(r.competition_id), int(r.season_id))) for r in cat.itertuples()],
                      value=(43, 106) if ((cat.competition_id == 43) & (cat.season_id == 106)).any() else None,
                      description="Liga:", style=estilo, layout=w.Layout(width="720px"))
    bt_carregar = w.Button(description="Carregar temporada", button_style="info", layout=w.Layout(width="190px"))
    jogo = w.Dropdown(options=[("Todos os jogos", None)], description="Jogo:", style=estilo, layout=w.Layout(width="720px"))
    time = w.Dropdown(options=[], description="Time:", style=estilo, layout=w.Layout(width="420px"))
    jogador = w.Dropdown(options=[("Todos os jogadores (time)", None)], description="Jogador:", style=estilo,
                         layout=w.Layout(width="420px"))
    mapas = w.SelectMultiple(options=PAINEIS, value=tuple(PAINEIS), description="Mapas:", rows=len(PAINEIS),
                             style=estilo, layout=w.Layout(width="420px"))
    ver_tab = w.Checkbox(value=True, description="Ver números (tabela)", indent=False)
    ver_fig = w.Checkbox(value=True, description="Ver mapas", indent=False)
    gravar = w.Checkbox(value=False, description="Salvar PNG", indent=False)
    bt_gerar = w.Button(description="Gerar relatório", button_style="success", layout=w.Layout(width="190px"))
    status = w.HTML()
    saida = w.Output()
    estado = {}

    def ao_carregar(_=None):
        comp, temp = liga.value
        status.value = "<i>carregando eventos...</i>"
        ev = carregar_eventos(comp, temp)
        estado.update(ev=ev, titulo=cat[(cat.competition_id == comp) & (cat.season_id == temp)].rotulo.iloc[0].split(" (")[0])
        part = carregar_partidas(comp, temp)
        jogo.options = [("Todos os jogos", None)] + [(r.rotulo, int(r.match_id)) for r in part.itertuples()]
        atualizar_times()
        status.value = (f"<span style='color:#188038'>{len(ev):,} eventos | {part.match_id.nunique()} jogos | "
                        f"{ev.team_name.nunique()} times</span>").replace(",", ".")

    def atualizar_times(_=None):
        ev = estado.get("ev")
        if ev is None:
            return
        e = ev if jogo.value is None else ev[ev.match_id == jogo.value]
        times = sorted(e.team_name.dropna().unique())
        time.options = times
        if times:
            time.value = "Brazil" if "Brazil" in times else times[0]
        atualizar_jogadores()

    def atualizar_jogadores(_=None):
        ev = estado.get("ev")
        if ev is None or time.value is None:
            return
        e = ev[ev.team_name == time.value]
        if jogo.value is not None:
            e = e[e.match_id == jogo.value]
        cont = e.dropna(subset=["player_id"]).groupby(["player_id", "player_name"], observed=True).size().reset_index(name="n")
        cont = cont.sort_values("player_name")
        jogador.options = [("Todos os jogadores (time)", None)] + [(f"{r.player_name} ({r.n} eventos)", float(r.player_id))
                                                                     for r in cont.itertuples()]

    def ao_gerar(_=None):
        saida.clear_output()
        with saida:
            if "ev" not in estado:
                print("Carregue a temporada primeiro."); return
            fig, tab = relatorio(estado["ev"], time.value, jogador.value, jogo.value, list(mapas.value), estado["titulo"])
            if ver_tab.value:
                display(tab.style.format({"por 90": "{:.2f}", "%": "{:.1f}"}, na_rep="").hide(axis="index"))
            if gravar.value:
                quem = jogador.label.split(" (")[0] if jogador.value is not None else "time"
                print("Salvo em:", salvar(fig, f"{quem}_{time.value}_{estado['titulo']}_{jogo.label[:10]}"))
            if ver_fig.value:
                plt.show()
            else:
                plt.close(fig)

    bt_carregar.on_click(ao_carregar)
    jogo.observe(atualizar_times, names="value")
    time.observe(atualizar_jogadores, names="value")
    bt_gerar.on_click(ao_gerar)
    cab = w.HTML("<h3 style='margin:4px 0;color:#1a73e8'>StatsBomb Open Data | Relatório ofensivo com mapas</h3>"
                 "<div style='color:#5f6368'>1) liga e temporada → Carregar · 2) jogo (opcional) e time · "
                 "3) jogador (ou o time inteiro) e os mapas → Gerar relatório</div>")
    display(w.VBox([cab, w.HBox([liga, bt_carregar]), status, jogo, w.HBox([time, jogador]),
                    w.HBox([mapas, w.VBox([ver_tab, ver_fig, gravar, bt_gerar])]), saida]))
    if liga.value is not None:
        ao_carregar()
