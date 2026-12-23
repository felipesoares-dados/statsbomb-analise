"""MCDA (métodos multicritério de apoio à decisão) para ranquear jogadores por posição (Passo 05, aula de análise de mercado).

  1. critérios      métricas por 90, agrupadas nas 5 categorias da aula
  2. alternativas   jogadores da mesma posição, com minutos mínimos
  3. pesos          AHP (comparação par a par, com teste de coerência) ou CRITIC (tirados dos dados)
  4. ranking        soma ponderada e TOPSIS (compensatórios) e soma com veto (não compensatório)

Nota de cada critério = percentil entre os jogadores da mesma posição na mesma base (0 a 100). Nota da categoria = média dos
critérios dela. Ações sem bola são corrigidas pela posse do adversário e as de construção pela posse do próprio time.
"""
from __future__ import annotations

import unicodedata
from functools import lru_cache

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from . import zscore as zs
from .config import AZUL, CAMPO_X, CAMPO_Y, CINZA, CONSUMO, LARANJA

LIGAS_2015 = ((2, 27), (11, 27), (12, 27), (7, 27))
COPA_2022 = ((43, 106),)
NOME_COMP = {(2, 27): "Premier League", (11, 27): "La Liga", (12, 27): "Serie A", (7, 27): "Ligue 1", (43, 106): "Copa 2022"}
BASES = {"4 ligas da Europa, 2015/16 (900+ min)": (LIGAS_2015, 900), "Copa do Mundo 2022 (270+ min)": (COPA_2022, 270)}

CATEGORIAS = {
    "Ataque e finalização": {"npxg": "xG sem pênalti", "npgols": "Gols sem pênalti", "npchutes": "Finalizações"},
    "Defesa e defesa de área": {"desarmes": "Duelos defensivos ganhos", "intercep": "Interceptações certas",
                                "aereos": "Duelos aéreos ganhos", "cortes_area": "Cortes e bloqueios na própria área",
                                "driblado": "Foi driblado (menos é melhor)"},
    "Criação": {"xa": "xA (modelo)", "passes_chute": "Passes para finalização", "passes_area": "Passes para a área",
                "dribles": "Dribles certos"},
    "Pressão e pós-perda": {"pressoes": "Pressões", "contrapressoes": "Pressões logo após perder a bola",
                            "pressoes_ataque": "Pressões no campo de ataque"},
    "Construção": {"prog": "Passes progressivos certos", "conducoes": "Conduções progressivas",
                   "passes": "Passes certos", "pct_pressionado": "% de passes certos sob pressão"},
}
CATS = list(CATEGORIAS)
CRITERIOS = {c: n for d in CATEGORIAS.values() for c, n in d.items()}
CAT_DE = {c: cat for cat, d in CATEGORIAS.items() for c in d}
INVERTIDOS = {"driblado"}
SEM_BOLA = ["desarmes", "intercep", "aereos", "cortes_area", "driblado", "pressoes", "contrapressoes", "pressoes_ataque"]
COM_POSSE = ["prog", "conducoes", "passes"]
POSICOES = ["Zagueiro", "Lateral", "Volante", "Meia", "Ponta", "Centroavante"]

# Comparações par a par do AHP na escala de Saaty (1 = igual, 3 = um pouco mais, 5 = mais, 7 = muito mais, 9 = extremo; frações = o
# contrário). Ordem: ataque x defesa, ataque x criação, ataque x pressão, ataque x construção, defesa x criação, defesa x pressão,
# defesa x construção, criação x pressão, criação x construção, pressão x construção. SÃO UMA PROPOSTA: quem decide deve revisar.
JULGAMENTOS = {
    "Zagueiro":     [1/9, 1/2, 1/3, 1/5, 8, 5, 3, 1/2, 1/4, 1/2],
    "Lateral":      [1/6, 1/4, 1/3, 1/4, 2, 3, 2, 2, 1, 1/2],
    "Volante":      [1/6, 1/3, 1/5, 1/6, 4, 2, 1, 1/3, 1/4, 1/2],
    "Meia":         [2, 1/3, 1, 1/2, 1/4, 1/2, 1/3, 3, 2, 1/2],
    "Ponta":        [5, 1, 3, 3, 1/5, 1/3, 1/3, 4, 3, 1],
    "Centroavante": [7, 3, 4, 5, 1/4, 1/3, 1/2, 2, 2, 2],
}
RI_5 = 1.12                                       # índice aleatório de Saaty para 5 critérios
VETO_PESO, VETO_NOTA = 0.20, 35                   # categoria essencial = peso de 20%+; nota abaixo de 35 elimina


def _sem_acento(t) -> str:
    return unicodedata.normalize("NFKD", str(t)).encode("ascii", "ignore").decode().lower()


# ------------------------------------------------------------------------------------------------ dados
def _dos_eventos(comp: int, temp: int) -> pd.DataFrame:
    """O que não está na tabela por temporada: sem pênalti, defesa da própria área, contrapressão, passes sob pressão e posse."""
    e = pd.read_parquet(CONSUMO / "eventos" / f"{comp}_{temp}.parquet",
                        columns=["match_id", "period", "team_name", "player_id", "type_name", "location_x_m", "location_y_m", "counterpress",
                                 "under_pressure", "passe_certo", "shot_type_name", "shot_outcome_name", "shot_statsbomb_xg"])
    e = e[(e.period <= 4) & e.player_id.notna()]
    tipo = e.type_name.astype(str)
    b = lambda c: e[c].astype("boolean").fillna(False).astype(bool)                     # noqa: E731
    passe, pz = tipo == "Pass", tipo == "Pressure"
    chute = (tipo == "Shot") & (e.shot_type_name.astype(str) != "Penalty")
    area = (e.location_x_m <= 16.5) & ((e.location_y_m - CAMPO_Y / 2).abs() <= 20.16)
    f = pd.DataFrame({"player_id": e.player_id, "npchutes": chute, "npgols": chute & (e.shot_outcome_name.astype(str) == "Goal"),
                      "npxg": e.shot_statsbomb_xg.where(chute, 0).fillna(0), "cortes_area": tipo.isin(["Clearance", "Block"]) & area,
                      "pressoes": pz, "contrapressoes": pz & b("counterpress"), "pressoes_ataque": pz & (e.location_x_m > CAMPO_X / 2),
                      "passes_press": passe & b("under_pressure"), "passes_press_certos": passe & b("under_pressure") & b("passe_certo")})
    out = f.groupby("player_id").sum()
    n = e[passe].groupby(["match_id", "team_name"], observed=True).size().rename("n").reset_index()
    n["posse"] = 100 * n.n / n.groupby("match_id").n.transform("sum")                  # posse = % dos passes do jogo
    pj = e.groupby(["player_id", "match_id", "team_name"], observed=True).size().rename("ev").reset_index().merge(n, on=["match_id", "team_name"])
    out["posse"] = pj.groupby("player_id").posse.mean()
    out["time"] = pj.groupby(["player_id", "team_name"], observed=True).ev.sum().reset_index().sort_values("ev") \
                    .drop_duplicates("player_id", keep="last").set_index("player_id").team_name.astype(str)
    return out


@lru_cache(maxsize=4)
def base(ligas: tuple = LIGAS_2015, minimo: int = 900) -> pd.DataFrame:
    """Uma linha por jogador e competição: critérios por 90 (corrigidos pela posse), nota de cada critério e de cada categoria."""
    partes = []
    for comp, temp in ligas:
        t = zs.tabela(comp, temp).merge(_dos_eventos(comp, temp), left_on="player_id", right_index=True, suffixes=("_tab", ""))
        t["liga"] = NOME_COMP[(comp, temp)]
        partes.append(t[(t.minutos >= minimo) & t.grupo.isin(POSICOES)])
    t = pd.concat(partes, ignore_index=True)
    p90 = 90 / t.minutos
    for c in ["npxg", "npgols", "npchutes", "cortes_area", "pressoes", "contrapressoes", "pressoes_ataque"]:
        t[c] = t[c].astype(float) * p90
    t["desarmes"], t["intercep"] = t.def_duelo_certas_p90, t.def_interceptacao_certas_p90
    t["aereos"], t["driblado"] = t.duelos_aereos_ganhos_p90, t.def_driblado_total_p90
    t["xa"], t["passes_chute"], t["passes_area"], t["dribles"] = t.xa_modelo_p90, t.passes_para_chute_p90, t.passes_para_area_p90, t.dribles_certos_p90
    t["prog"], t["conducoes"], t["passes"] = t.passes_progressivos_certos_p90, t.conducoes_progressivas_p90, t.passes_certos_p90
    t["pct_pressionado"] = 100 * t.passes_press_certos / t.passes_press.where(t.passes_press > 0)
    for c in SEM_BOLA:
        t[c] = t[c].fillna(0) * 50 / (100 - t.posse)
    for c in COM_POSSE:
        t[c] = t[c].fillna(0) * 50 / t.posse
    for c in CRITERIOS:
        t[c] = t[c].astype(float)
        g = t.groupby("grupo")[c]
        r, n = g.rank(method="average"), g.transform("count")
        t[f"n_{c}"] = 100 * (r - 0.5) / n                                                # percentil com empates no meio
        if c in INVERTIDOS:
            t[f"n_{c}"] = 100 - t[f"n_{c}"]
    for cat, crit in CATEGORIAS.items():
        t[cat] = t[[f"n_{c}" for c in crit]].mean(axis=1)
    t["rotulo"] = t.nome + " | " + t.time + " | " + t.grupo + " | " + t.liga
    cols = ["player_id", "nome", "player_name", "time", "liga", "grupo", "minutos", "posse", "rotulo"] + list(CRITERIOS) + [f"n_{c}" for c in CRITERIOS] + CATS
    return t[cols].copy()


# ------------------------------------------------------------------------------------------------ pesos
def matriz(julgamentos: list[float]) -> pd.DataFrame:
    m = np.eye(5)
    m[np.triu_indices(5, 1)] = julgamentos
    for i, j in zip(*np.triu_indices(5, 1)):
        m[j, i] = 1 / m[i, j]
    return pd.DataFrame(m, CATS, CATS)


def ahp(julgamentos: list[float]) -> tuple[pd.Series, float]:
    """Pesos (autovetor principal) e razão de consistência: até 0,10 as comparações são coerentes entre si."""
    m = matriz(julgamentos).to_numpy()
    val, vec = np.linalg.eig(m)
    k = int(np.argmax(val.real))
    w = np.abs(vec[:, k].real)
    return pd.Series(w / w.sum(), CATS), float((val[k].real - 5) / 4 / RI_5)


def critic(b: pd.DataFrame) -> pd.Series:
    """CRITIC: pesa mais a categoria que separa mais os jogadores (desvio) e que repete menos as outras (correlação baixa)."""
    x = b[CATS]
    c = x.std() * (1 - x.corr()).sum()
    return c / c.sum()


def pesos_ahp() -> pd.DataFrame:
    return pd.DataFrame({p: ahp(j)[0] for p, j in JULGAMENTOS.items()}).T


# ------------------------------------------------------------------------------------------------ ranking
def topsis(x: pd.DataFrame, w: pd.Series) -> pd.Series:
    """Proximidade (0 a 100) do jogador ideal (melhor nota de cada categoria) em relação ao pior possível no grupo."""
    v = x[CATS] * w
    d_bom, d_ruim = np.sqrt(((v - v.max()) ** 2).sum(axis=1)), np.sqrt(((v - v.min()) ** 2).sum(axis=1))
    return 100 * d_ruim / (d_bom + d_ruim)


def ranquear(b: pd.DataFrame, posicao: str, w: pd.Series | None = None) -> pd.DataFrame:
    """Ranking de uma posição: nota (soma ponderada), TOPSIS, nota com pesos iguais e se cai no veto."""
    w = ahp(JULGAMENTOS[posicao])[0] if w is None else w[CATS] / w[CATS].sum()
    g = b[b.grupo == posicao].copy()
    g["nota"] = g[CATS] @ w
    g["nota_igual"] = g[CATS].mean(axis=1)
    g["topsis"] = topsis(g, w)
    ess = [c for c in CATS if w[c] >= VETO_PESO]
    g["veto"] = [", ".join(c for c in ess if r[c] < VETO_NOTA) for _, r in g[CATS].iterrows()]
    for c in ["nota", "nota_igual", "topsis"]:
        g[f"pos_{c}"] = g[c].rank(ascending=False, method="min").astype(int)
    ok = g.veto == ""
    g["pos_veto"] = g.nota.where(ok).rank(ascending=False, method="min")
    return g.sort_values("nota", ascending=False)


def estabilidade(b: pd.DataFrame, posicao: str, top: int = 10, variacao: float = 0.3, n: int = 2000, semente: int = 42) -> pd.Series:
    """Sorteia pesos até ±30% em volta dos escolhidos: em que % das vezes o jogador fica no top 10?"""
    w = ahp(JULGAMENTOS[posicao])[0].to_numpy()
    g = b[b.grupo == posicao]
    ws = w * np.random.default_rng(semente).uniform(1 - variacao, 1 + variacao, (n, 5))
    notas = g[CATS].to_numpy() @ (ws / ws.sum(1, keepdims=True)).T
    pos = (-notas).argsort(0).argsort(0)
    return pd.Series(100 * (pos < top).mean(1), g.index)


# ------------------------------------------------------------------------------------------------ gráficos
def _virgula(v: float, casas: int = 0) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def grafico_pesos(p: pd.DataFrame, titulo: str):
    """Tabela colorida: quanto cada categoria pesa em cada posição (%)."""
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(p) + 1.9))
    ax.imshow(100 * p.to_numpy(), cmap="Blues", vmin=0, vmax=65, aspect="auto")
    for i in range(len(p)):
        for k in range(5):
            v = 100 * p.iat[i, k]
            ax.text(k, i, f"{v:.0f}%", ha="center", va="center", fontsize=11, color="white" if v > 40 else "#202124")
    ax.set_xticks(range(5), [c.replace(" e ", "\ne ") for c in CATS]); ax.xaxis.tick_top(); ax.set_yticks(range(len(p)), p.index)
    ax.tick_params(length=0); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo, loc="left", fontsize=12, fontweight="bold", pad=14)
    fig.text(0.01, 0.01, "Cada linha soma 100% (arredondado). Azul mais forte = pesa mais naquela posição.", fontsize=9, color="#3c4043")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def grafico_ranking(r: pd.DataFrame, posicao: str, w: pd.Series, top: int = 15, fonte: str = ""):
    """Top da posição: a barra é a nota final, dividida em quantos pontos vieram de cada categoria."""
    cores = dict(zip(CATS, ["#e8710a", "#1a73e8", "#9334e6", "#12a4af", "#80868b"]))
    g = r.head(top)
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(g) + 2.2))
    for i, (_, l) in enumerate(g.iterrows()):
        esq = 0
        for c in CATS:
            ax.barh(i, l[c] * w[c], left=esq, color=cores[c], edgecolor="white", height=0.72)
            esq += l[c] * w[c]
        ax.text(esq + 0.8, i, _virgula(l.nota) + (f"   veto: {l.veto}" if l.veto else ""), va="center", fontsize=10,
                color="#c5221f" if l.veto else "#202124")
    ax.set_yticks(range(len(g)), [f"{k}. {l.nome} ({l.time})" for k, (_, l) in enumerate(g.iterrows(), 1)]); ax.invert_yaxis()
    ax.set_xlim(0, 118); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("nota final (0 a 100) = soma dos pontos de cada categoria")
    ax.grid(False); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{posicao}: maiores notas com os pesos da posição", loc="left", fontsize=13, fontweight="bold", pad=34)
    ax.legend([Line2D([], [], marker="s", ls="", color=cores[c], markersize=9) for c in CATS], [f"{c} ({100 * w[c]:.0f}%)" for c in CATS],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=5, frameon=False, fontsize=8.5, columnspacing=1, handletextpad=0.2)
    fig.text(0.01, 0.005, f"Entre parênteses, o peso da categoria. A nota não é porcentagem de acerto. {fonte} Dados: StatsBomb Open Data.",
             fontsize=8.5, color="#3c4043")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ------------------------------------------------------------------------------------------------ comparar dois jogadores
def achar(b: pd.DataFrame, nome: str) -> int:
    """Índice do jogador pelo nome (sem acento funciona). Se houver mais de um, usa o de mais minutos e avisa."""
    alvo = _sem_acento(nome)
    q = b[(b.rotulo + " " + b.player_name.astype(str)).map(lambda s: all(p in _sem_acento(s) for p in alvo.split()))]
    if q.empty:
        raise ValueError(f"Nenhum jogador com '{nome}' nesta base.")
    q = q.sort_values("minutos", ascending=False)
    if len(q) > 1:
        print(f"'{nome}': {len(q)} encontrados; usando {q.rotulo.iloc[0]}. Outros: " + "; ".join(q.rotulo.iloc[1:4]))
    return int(q.index[0])


def tabela_comparacao(b: pd.DataFrame, a: int, c: int) -> pd.DataFrame:
    """Critério a critério: o valor por 90 e a colocação de cada um entre os jogadores da própria posição."""
    A, C = b.loc[a], b.loc[c]
    out = []
    for crit, nome in CRITERIOS.items():
        l = {"Categoria": CAT_DE[crit], "Critério (por 90 min)": nome}
        for quem in (A, C):
            g = b.loc[b.grupo == quem.grupo, f"n_{crit}"]
            l[quem.nome] = _virgula(quem[crit], 1 if crit in ("passes", "pct_pressionado") else 2) + ("%" if crit == "pct_pressionado" else "")
            l[f"{quem.nome}: colocação"] = f"{int((g > quem[f'n_{crit}'] + 1e-9).sum()) + 1}º de {g.notna().sum()}"
        d = A[f"n_{crit}"] - C[f"n_{crit}"]
        l["Melhor"] = "parecidos" if abs(d) < 10 else (A.nome if d > 0 else C.nome)
        out.append(l)
    return pd.DataFrame(out)


def comparar(b: pd.DataFrame, jogador_a: str | int, jogador_b: str | int, pesos_de: str | None = None):
    """Figura e tabela de dois jogadores. Aceita nome ou índice. `pesos_de` = posição que define os pesos (padrão: a do primeiro)."""
    a = achar(b, jogador_a) if isinstance(jogador_a, str) else int(jogador_a)
    c = achar(b, jogador_b) if isinstance(jogador_b, str) else int(jogador_b)
    if a == c:
        raise ValueError("Escolha dois jogadores diferentes.")
    A, C = b.loc[a], b.loc[c]
    pesos_de = pesos_de or A.grupo
    w = ahp(JULGAMENTOS[pesos_de])[0]
    nota = {k: float(b.loc[k, CATS].astype(float) @ w) for k in (a, c)}
    fig, ax = plt.subplots(figsize=(11.5, 10.5))
    y, ticks, rot = 0.0, [], []
    for cat, crit in CATEGORIAS.items():
        for k, (campo, nome, geral) in enumerate([(cat, f"{cat.upper()} (peso {100 * w[cat]:.0f}%)", True)] + [(f"n_{x}", n, False) for x, n in crit.items()]):
            va, vc = float(A[campo]), float(C[campo])
            ax.plot([va, vc], [y, y], color="#bdc1c6", lw=5 if geral else 2, zorder=1, solid_capstyle="round")
            ax.scatter([va], [y], s=190 if geral else 70, color=AZUL, edgecolor="white", zorder=3)
            ax.scatter([vc], [y], s=190 if geral else 70, color=LARANJA, edgecolor="white", marker="D", zorder=3)
            ticks.append(y); rot.append((nome, geral)); y += 1
        y += 0.7
    ax.set_yticks(ticks, [r for r, _ in rot], fontsize=9.5)
    for lb, (_, geral) in zip(ax.get_yticklabels(), rot):
        lb.set_fontweight("bold" if geral else "normal")
    ax.invert_yaxis(); ax.set_xlim(-2, 102); ax.set_xticks([0, 25, 50, 75, 100], ["0\n(pior da posição)", "25", "50\n(meio)", "75", "100\n(melhor)"])
    ax.axvline(50, color=CINZA, lw=1, ls="--", zorder=0); ax.grid(False); ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(f"{A.nome} x {C.nome}", x=0.02, ha="left", fontsize=17, fontweight="bold", y=0.985)
    for k, (quem, cor, m) in enumerate([(A, AZUL, "o"), (C, LARANJA, "D")]):
        yy = 0.94 - 0.026 * k
        fig.add_artist(Line2D([0.03], [yy + 0.005], marker=m, color=cor, markersize=10, ls=""))
        fig.text(0.045, yy, f"{quem.nome}: {quem.grupo}, {quem.time}, {quem.liga}, {quem.minutos:.0f} min  |  nota com pesos de {pesos_de.lower()}: "
                            f"{_virgula(nota[int(quem.name)])}", fontsize=10.5)
    aviso = "" if A.grupo == C.grupo else " Atenção: posições diferentes; cada um é medido contra a própria posição."
    fig.text(0.02, 0.012, "Como ler: quanto mais à direita, melhor entre os jogadores da mesma posição nesta base. Ponto grande = média da categoria.\n"
             "A nota junta as 5 categorias com o peso da posição; não é porcentagem de acerto." + aviso + " Dados: StatsBomb Open Data.", fontsize=9, color="#3c4043")
    fig.tight_layout(rect=(0, 0.045, 1, 0.905))
    return fig, tabela_comparacao(b, a, c)


def painel_comparar(devolver: bool = False):
    """Botões: escolha a base, digite parte do nome dos dois jogadores e gere a comparação."""
    import ipywidgets as w
    from IPython.display import clear_output, display

    est, meia = {"description_width": "110px"}, w.Layout(width="48%")
    qual = w.Dropdown(options=list(BASES), description="Base:", style=est, layout=w.Layout(width="60%"))
    busca = [w.Text(placeholder="nome, time ou posição (sem acento funciona)", description=f"Jogador {k}:", style=est, layout=meia) for k in "AB"]
    lista = [w.Select(options=[], rows=8, layout=meia) for _ in "AB"]
    pesos = w.Dropdown(options=["posição do jogador A"] + POSICOES, description="Pesos de:", style=est)
    botao = w.Button(description="Comparar", button_style="primary", icon="exchange", layout=w.Layout(width="200px"))
    saida, aviso = w.Output(), w.HTML()

    def dados():
        return base(*BASES[qual.value])

    def filtrar(k):
        b = dados()
        q = b[b.rotulo.map(lambda s: all(p in _sem_acento(s) for p in _sem_acento(busca[k].value).split()))].sort_values("minutos", ascending=False).head(200)
        lista[k].options = list(zip(q.rotulo, q.index))

    def trocar_base(*_):
        aviso.value = "<i>carregando a base...</i>"
        filtrar(0); filtrar(1)
        aviso.value = f"{len(dados())} jogadores nesta base."

    def gerar(*_):
        with saida:
            clear_output(wait=True)
            if lista[0].value is None or lista[1].value is None or lista[0].value == lista[1].value:
                print("Escolha dois jogadores diferentes nas listas."); return
            fig, tab = comparar(dados(), int(lista[0].value), int(lista[1].value), None if pesos.value.startswith("posição") else pesos.value)
            display(fig); plt.close(fig)
            display(tab.style.hide(axis="index"))

    for k in (0, 1):
        busca[k].observe(lambda _, k=k: filtrar(k), names="value")
    qual.observe(trocar_base, names="value"); botao.on_click(gerar)
    trocar_base()
    caixa = w.VBox([qual, w.HBox(busca), w.HBox(lista), w.HBox([pesos, botao]), aviso, saida])
    caixa.controles = {"base": qual, "busca": busca, "lista": lista, "botao": botao, "saida": saida, "pesos": pesos}
    display(caixa)
    return caixa if devolver else None               # devolver=True só para testes
