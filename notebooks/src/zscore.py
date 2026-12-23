"""Z-score por posição e o gráfico de pizza (aula de 21/12: z_score.R e viz.R, portados para Python).

Diferença em relação à aula: lá o z-score é calculado sobre todos os jogadores juntos; aqui, dentro do mesmo grupo de
posição, competição e temporada, com minutos mínimos. Assim a interceptação de um zagueiro é comparada com a de outros
zagueiros, e não com a de um ponta.
"""
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .config import AZUL, CINZA, CONSUMO, LIMPOS, PASTA_PROJETO

sys.path.insert(0, str(PASTA_PROJETO / "scripts"))
import sb_05_comparar as comp  # noqa: E402  (posição principal de cada jogador na temporada)

INVERTIDAS = {"def_driblado_total_p90"}          # métricas em que menos é melhor: o sinal do z é trocado


def tabela(competition_id: int, season_id: int) -> pd.DataFrame:
    """Jogador x temporada: métricas por 90 (Passo 3), ações defensivas (sb_07) e grupo de posição."""
    t = pd.read_parquet(CONSUMO / "jogador_temporada.parquet")
    t = t[(t.competition_id == competition_id) & (t.season_id == season_id)]
    d = pd.read_parquet(CONSUMO / "jogador_defesa.parquet").drop(columns="minutos")
    t = t.merge(d, on=["competition_id", "season_id", "player_id"], how="left")
    t = t.merge(comp.posicao_principal(), on=["competition_id", "season_id", "player_id"], how="left")
    t["nome"] = t.player_nickname.astype(object).where(t.player_nickname.notna(), t.player_name).astype(str)
    return t


def zscore(t: pd.DataFrame, cols: list[str], minimo: float = 900) -> pd.DataFrame:
    """Z = (valor - média do grupo) / desvio-padrão do grupo, por grupo de posição, só com quem tem `minimo` minutos.

    Colunas novas: <col>_z e, para comparar, <col>_pct (percentil no mesmo grupo, empates no meio)."""
    t = t[t.minutos >= minimo].copy()
    for c in cols:
        g = t.groupby("grupo")[c]
        z = (t[c] - g.transform("mean")) / g.transform("std")
        t[f"{c}_z"] = -z if c in INVERTIDAS else z
        pct = g.rank(pct=True, method="average") * 100
        t[f"{c}_pct"] = 100 - pct if c in INVERTIDAS else pct
    return t


def pizza(linha: pd.Series, cols: list[str], nomes: dict[str, str], titulo: str, sub: str):
    """Pizza da aula: cada fatia é uma métrica; o raio vai de -3 a +3 desvios-padrão, e o círculo tracejado é a média do grupo."""
    z = np.array([float(linha[f"{c}_z"]) for c in cols])
    raio = np.clip(z, -3, 3) / 3 + 1                          # -3 -> 0, média -> 1, +3 -> 2 (mesma escala da aula)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
    fig, ax = plt.subplots(figsize=(8.5, 10), subplot_kw={"projection": "polar"})
    fig.subplots_adjust(top=0.86, bottom=0.15)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    cores = [AZUL if v >= 0 else CINZA for v in z]
    ax.bar(ang, raio, width=2 * np.pi / len(cols) * 0.94, color=cores, edgecolor="white", linewidth=2, zorder=2)
    teta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(teta, np.ones_like(teta), color="#202124", lw=1.2, ls="--", zorder=3)
    for a, r, v in zip(ang, raio, z):
        ax.text(a, min(r, 2) + 0.17, f"{v:+.1f}".replace(".", ","), ha="center", va="center", fontsize=9.5, fontweight="bold",
                color="#202124", zorder=4)
    ax.set_xticks(ang, [nomes[c] for c in cols], fontsize=9.5)
    ax.tick_params(axis="x", pad=22)
    ax.set_yticks([0, 1, 2], ["", "", ""]); ax.set_ylim(0, 2.35)
    ax.set_rlabel_position(0); ax.grid(color="#e8eaed"); ax.spines["polar"].set_visible(False)
    fig.suptitle(titulo, fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945, sub, ha="center", fontsize=9.5, color="#5f6368")
    fig.legend(handles=[Patch(color=AZUL, label="acima da média do grupo (z positivo)"),
                        Patch(color=CINZA, label="abaixo da média do grupo (z negativo)")],
               loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012, "Como ler: centro = 3 desvios-padrão abaixo da média; círculo tracejado = média do grupo; borda = 3 acima. "
             "Número na ponta = z-score.\nDados: StatsBomb Open Data.",
             ha="center", fontsize=8.5, color="#5f6368")
    return fig


def competicoes() -> pd.DataFrame:
    return pd.read_parquet(LIMPOS / "competicoes.parquet", columns=["competition_id", "season_id", "competition_name", "season_name"])
