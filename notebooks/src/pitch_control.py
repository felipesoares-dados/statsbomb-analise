"""Pitch control com as fotos 360 da StatsBomb (Passo 04).

O que a StatsBomb 360 aberta TEM: a posição de todos os jogadores que a câmera via no instante de cada evento, e se cada
um é companheiro de quem fez a ação. O que ela NÃO tem: velocidade, direção da corrida e quem é cada jogador (só quem fez
a ação é identificado). Por isso este pitch control é o modelo de tempo até a bola com todos parados:

    tempo até um ponto = 0,7 s de reação + distância / 5 m/s
    controle do ataque = 1 / (1 + exp(-(t_defesa - t_ataque) · π / (√3 · 0,45)))   (forma do modelo de Spearman, 2018)

t_ataque e t_defesa são os tempos do jogador mais rápido de cada lado. Só conta a parte do campo que a câmera via.
Com dados de rastreamento (25 fotos por segundo) daria para usar velocidade e direção; esses dados não são abertos.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path as MPath
from mplsoccer import VerticalPitch

from .config import CAMPO_X, CAMPO_Y, CONSUMO, LIMPOS

NX, NY = 36, 24
REACAO, VEL, SIGMA = 0.7, 5.0, 0.45
CX = (np.arange(NX) + 0.5) * CAMPO_X / NX
CY = (np.arange(NY) + 0.5) * CAMPO_Y / NY
GX, GY = np.meshgrid(CX, CY, indexing="ij")
PONTOS = np.column_stack([GX.ravel(), GY.ravel()])                     # (NX*NY, 2)
K = np.pi / (np.sqrt(3) * SIGMA)


def carregar_passes_360(competition_id: int, season_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ev = pd.read_parquet(CONSUMO / "eventos" / f"{competition_id}_{season_id}.parquet",
                         columns=["id", "match_id", "team_name", "type_name", "pass_type_name", "location_x_m", "location_y_m",
                                  "pass_end_location_x_m", "pass_end_location_y_m", "passe_certo", "pass_recipient_id",
                                  "pass_recipient_name", "player_name", "jogador_apelido"])
    ev = ev[(ev.type_name == "Pass") & ev.pass_type_name.isna()]           # passe de bola rolando
    q = pd.read_parquet(LIMPOS / "three_sixty" / f"quadros_{competition_id}_{season_id}.parquet")
    j = pd.read_parquet(LIMPOS / "three_sixty" / f"jogadores_{competition_id}_{season_id}.parquet",
                        columns=["event_uuid", "teammate", "location_x_m", "location_y_m"])
    j["event_uuid"] = j.event_uuid.astype(str)
    ev = ev[ev.id.isin(set(q.event_uuid))]
    return ev, q.set_index("event_uuid"), j


def _matrizes(j: pd.DataFrame, ids: list[str]):
    """Posições em matrizes (fotos x 22) com NaN onde não há jogador, separadas em ataque (companheiros) e defesa."""
    sub = j[j.event_uuid.isin(set(ids))]
    pos = {u: i for i, u in enumerate(ids)}
    sub = sub.assign(f=sub.event_uuid.map(pos)).sort_values(["f", "teammate"])
    sub["k"] = sub.groupby(["f", "teammate"]).cumcount()
    out = {}
    for lado, tm in [("ataque", True), ("defesa", False)]:
        s = sub[sub.teammate == tm]
        m = np.full((len(ids), 12, 2), np.nan, dtype=np.float32)
        s = s[s.k < 12]
        m[s.f.to_numpy(), s.k.to_numpy(), 0] = s.location_x_m.to_numpy()
        m[s.f.to_numpy(), s.k.to_numpy(), 1] = s.location_y_m.to_numpy()
        out[lado] = m
    return out


def controle(ev: pd.DataFrame, q: pd.DataFrame, j: pd.DataFrame, grupos: dict[str, np.ndarray], lote: int = 1500):
    """Para cada passe: grade (NX*NY) com o controle do time que passa e a máscara do que a câmera via.
    Devolve soma do controle e contagem por célula (para fazer média), e o controle no ponto onde o passe chegou."""
    warnings.filterwarnings("ignore", "All-NaN slice")
    soma = {g: np.zeros(NX * NY) for g in grupos}
    cont = {g: np.zeros(NX * NY) for g in grupos}
    no_destino = np.full(len(ev), np.nan)
    ids = ev.id.tolist()
    for a in range(0, len(ids), lote):
        bloco = ids[a:a + lote]
        m = _matrizes(j, bloco)
        # o passador (actor) é companheiro: já está em ataque. Completa a posição dele pelo evento (sempre conhecida)
        loc = ev.iloc[a:a + lote][["location_x_m", "location_y_m"]].to_numpy(np.float32)
        t = {}
        for lado in ("ataque", "defesa"):
            d = np.sqrt(((m[lado][:, :, None, :] - PONTOS[None, None, :, :]) ** 2).sum(-1))   # (f, 12, celulas)
            t[lado] = np.nanmin(REACAO + d / VEL, axis=1) if lado == "defesa" else np.fmin(
                np.nanmin(REACAO + d / VEL, axis=1), REACAO + np.sqrt(((loc[:, None, :] - PONTOS[None]) ** 2).sum(-1)) / VEL)
        t["defesa"] = np.where(np.isnan(t["defesa"]), 99.0, t["defesa"])
        pc = 1 / (1 + np.exp(-(t["defesa"] - t["ataque"]) * K))
        vis = np.zeros_like(pc, dtype=bool)
        for i, u in enumerate(bloco):
            va = q.at[u, "visible_area_m"]
            if va is not None and len(va) >= 6:
                vis[i] = MPath(np.asarray(va, float).reshape(-1, 2)).contains_points(PONTOS)
        pv = np.where(vis, pc, 0)
        for g, msk in grupos.items():
            mb = msk[a:a + len(bloco)]
            soma[g] += pv[mb].sum(0)
            cont[g] += vis[mb].sum(0)
        # controle no destino do passe (célula mais próxima)
        fim = ev.iloc[a:a + lote][["pass_end_location_x_m", "pass_end_location_y_m"]].to_numpy()
        ix = np.clip((fim[:, 0] / CAMPO_X * NX).astype(int), 0, NX - 1)
        iy = np.clip((fim[:, 1] / CAMPO_Y * NY).astype(int), 0, NY - 1)
        no_destino[a:a + len(bloco)] = pc[np.arange(len(bloco)), ix * NY + iy]
    return soma, cont, no_destino


def resumo(competition_id: int, season_id: int, time: str):
    """Mapas médios de controle: o time atacando, os adversários atacando o time, e a média da competição; e o controle
    no destino de cada passe (para saber quem recebe a bola em espaço dominado)."""
    ev, q, j = carregar_passes_360(competition_id, season_id)
    ev = ev.reset_index(drop=True)
    jogos_time = ev.loc[ev.team_name == time, "match_id"].unique()
    grupos = {"media": np.ones(len(ev), bool), "time": (ev.team_name == time).to_numpy(),
              "adversarios": (ev.match_id.isin(jogos_time) & (ev.team_name != time)).to_numpy()}
    soma, cont, dest = controle(ev, q, j, grupos)
    out = {g: soma[g] / np.maximum(cont[g], 1) for g in grupos} | {f"cont_{g}": cont[g] for g in grupos}
    return out, ev.assign(controle_destino=dest)


CMAP_CONTROLE = LinearSegmentedColormap.from_list("ctrl", ["#9aa0a6", "#ffffff", "#6CACE4", "#2B6CB0"])
CMAP_DIF = LinearSegmentedColormap.from_list("dif", ["#e8710a", "#f6c79f", "#f1f3f4", "#a9cdee", "#2B6CB0"])


def mapa(ax, grade: np.ndarray, cont: np.ndarray, titulo: str, diferenca: bool = False, minimo: int = 30):
    """Desenha a grade no campo da StatsBomb (ataque para cima). Células vistas em menos de `minimo` fotos ficam em branco."""
    pitch = VerticalPitch(pitch_type="statsbomb", line_color="#5f6368", linewidth=1, pitch_color="white", line_zorder=3,
                          pad_top=2, pad_bottom=2, pad_left=2, pad_right=2)
    pitch.draw(ax=ax)
    st = pitch.bin_statistic([0], [0], statistic="count", bins=(NX, NY))
    v = np.where(cont >= minimo, grade, np.nan).reshape(NX, NY).T
    st["statistic"] = v
    if diferenca:
        lim = np.nanmax(np.abs(v)) or 0.05
        pc = pitch.heatmap(st, ax=ax, cmap=CMAP_DIF, vmin=-lim, vmax=lim, edgecolor="none")
    else:
        pc = pitch.heatmap(st, ax=ax, cmap=CMAP_CONTROLE, vmin=0, vmax=1, edgecolor="none")
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    return pc
