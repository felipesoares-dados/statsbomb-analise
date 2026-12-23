"""Controle de espaço da defesa com os dados 360 (foto de cada evento): o trabalho SEM bola que o dado de evento não vê.

Ideia da aula (18/12/2026): pitch control divide o campo pelo tempo que cada jogador leva para chegar a cada ponto.
Aqui é a versão ESTÁTICA, porque o 360 aberto é uma foto: sem velocidade e sem nome dos jogadores (só colega, autor e goleiro).
Com todos parados e na mesma velocidade, "quem chega primeiro" = o jogador mais perto. Por isso tudo fica no NÍVEL DO TIME.

Para cada passe com bola rolando que tem foto 360 (coordenadas do time que ataca, atacando para x = 109,7 m):
  linha_altura_m        distância do gol defendido até a linha (média dos 4 defensores de linha mais recuados)
  linha_largura_m       distância entre o defensor de linha mais aberto de um lado e o do outro (y)
  bloco_comprimento_m   do defensor mais recuado ao mais adiantado (compactação vertical)
  maior_buraco_m        maior espaço entre dois vizinhos da linha (a "janela entre o zagueiro e o lateral")
  cobertura_atras_pct   % da faixa de 25 m atrás da linha (pontos a cada 2,5 m, entre 9 e 64 m de largura)
                        em que o defensor mais perto chega antes do atacante mais perto
  fim_controlado_defesa o ponto onde o passe termina está mais perto de um defensor do que de um atacante
  passe_nas_costas      o passe termina atrás da linha (x do fim > linha)
Só entram fotos com pelo menos 6 defensores de linha visíveis (o 360 mostra só o que a câmera viu).

Saídas (dados/consumo/espaco_360/):
  passes_360.parquet          uma linha por passe
  time_partida_360.parquet    médias por time que DEFENDE em cada partida + passes nas costas sofridos
Validação: taxa de acerto do passe quando o fim está no espaço da defesa x no espaço do ataque (tem que cair bastante).
"""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import sb_comum as sc

GOL_X = 120 * 0.9144
ATRAS_PROF, PASSO = 25.0, 2.5
GY = np.arange(9.0, 64.01, PASSO)                       # largura útil: um pouco além da grande área
OFF = np.arange(PASSO / 2, ATRAS_PROF, PASSO)           # profundidade atrás da linha
MIN_DEF = 6
SAIDA = sc.CONSUMO / "espaco_360"
COLS_EV = ["id", "match_id", "team_name", "type_name", "period", "minute", "location_x_m", "location_y_m",
           "pass_end_location_x_m", "pass_end_location_y_m", "pass_outcome_name", "pass_technique_name", "pass_type_name",
           "play_pattern_name"]
BOLA_PARADA = {"Corner", "Free Kick", "Goal Kick", "Throw-in", "Kick Off"}


def metricas_foto(df_fr, fim_x, fim_y):
    """df_fr: jogadores de UMA foto. Devolve dict com as métricas ou None se a foto não serve."""
    ata = df_fr[df_fr.teammate.to_numpy()]
    de = df_fr[~df_fr.teammate.to_numpy()]
    linha_def = de[~de.keeper.to_numpy()]
    if len(linha_def) < MIN_DEF:
        return None
    dx, dy = linha_def.location_x_m.to_numpy(), linha_def.location_y_m.to_numpy()
    ordem = np.argsort(-dx)[:4]                         # 4 mais recuados (mais perto do gol que defendem)
    lx, ly = dx[ordem], np.sort(dy[ordem])
    linha_x = float(lx.mean())
    out = {"linha_altura_m": GOL_X - linha_x, "linha_largura_m": float(ly[-1] - ly[0]),
           "bloco_comprimento_m": float(dx.max() - dx.min()), "maior_buraco_m": float(np.diff(ly).max()),
           "n_defensores_visiveis": len(linha_def)}
    # pitch control estático atrás da linha
    xs = linha_x + OFF
    xs = xs[xs < GOL_X]
    if len(xs):
        gx, gy = np.meshgrid(xs, GY, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        dd = np.hypot(pts[:, None, 0] - de.location_x_m.to_numpy()[None], pts[:, None, 1] - de.location_y_m.to_numpy()[None]).min(1)
        if len(ata):
            da = np.hypot(pts[:, None, 0] - ata.location_x_m.to_numpy()[None], pts[:, None, 1] - ata.location_y_m.to_numpy()[None]).min(1)
        else:
            da = np.full(len(pts), np.inf)
        out["cobertura_atras_pct"] = float(100 * (dd < da).mean())
    if not np.isnan(fim_x) and len(ata):
        d_def = np.hypot(de.location_x_m - fim_x, de.location_y_m - fim_y).min()
        d_ata = np.hypot(ata.location_x_m - fim_x, ata.location_y_m - fim_y).min()
        out["fim_controlado_defesa"] = bool(d_def < d_ata)
        out["dist_defensor_fim_m"] = float(d_def)
        out["passe_nas_costas"] = bool(fim_x > linha_x)
    return out


def processar(rotulo):
    fj = sc.LIMPOS / "three_sixty" / f"jogadores_{rotulo}.parquet"
    fe = sc.LIMPOS / "eventos" / f"{rotulo}.parquet"
    if not fj.exists() or not fe.exists():
        return None
    ev = pd.read_parquet(fe, columns=COLS_EV)
    ev = ev[(ev.type_name.astype(str) == "Pass") & ~ev.pass_type_name.astype(str).isin(BOLA_PARADA) & (ev.period < 5)]
    jog = pd.read_parquet(fj)
    jog["event_uuid"] = jog.event_uuid.astype(str)
    jog = jog[jog.event_uuid.isin(set(ev.id))]
    if jog.empty:
        return None
    ev = ev.set_index("id")
    linhas = []
    for uid, fr in jog.groupby("event_uuid", sort=False):
        e = ev.loc[uid]
        m = metricas_foto(fr, float(e.pass_end_location_x_m), float(e.pass_end_location_y_m))
        if m:
            m.update(id=uid, match_id=int(e.match_id), atacante=str(e.team_name), minute=int(e.minute),
                     certo=pd.isna(e.pass_outcome_name), enfiada=str(e.pass_technique_name) == "Through Ball",
                     x_passe_m=float(e.location_x_m))
            linhas.append(m)
    d = pd.DataFrame(linhas)
    comp, temp = rotulo.split("_")
    d["competition_id"], d["season_id"] = int(comp), int(temp)
    return d


def por_time(p):
    part = pd.read_parquet(sc.LIMPOS / "partidas.parquet", columns=["match_id", "home_team_name", "away_team_name"])
    p = p.merge(part, on="match_id", how="left")
    casa = p.atacante == p.home_team_name.astype(str)
    p["defensor"] = np.where(casa, p.away_team_name.astype(str), p.home_team_name.astype(str))
    g = p.groupby(["competition_id", "season_id", "match_id", "defensor"])
    t = g.agg(passes_com_foto=("id", "size"), linha_altura_m=("linha_altura_m", "median"),
              linha_largura_m=("linha_largura_m", "median"), bloco_comprimento_m=("bloco_comprimento_m", "median"),
              maior_buraco_m=("maior_buraco_m", "median"), cobertura_atras_pct=("cobertura_atras_pct", "mean"),
              passes_nas_costas=("passe_nas_costas", "sum"),
              passes_nas_costas_certos=("passe_nas_costas", lambda s: int((s & p.loc[s.index, "certo"]).sum())))
    t["pct_costas_certos"] = (100 * t.passes_nas_costas_certos / t.passes_nas_costas.where(t.passes_nas_costas > 0)).round(1)
    return t.reset_index()


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    rotulos = sorted(f.stem.replace("jogadores_", "") for f in (sc.LIMPOS / "three_sixty").glob("jogadores_*.parquet"))
    if len(sys.argv) > 1:
        rotulos = [r for r in rotulos if r in sys.argv[1:]]
    partes, t0 = [], time.time()
    for r in rotulos:
        d = processar(r)
        if d is not None:
            partes.append(d)
            print(f"{r}: {len(d):,} passes com foto | {time.time() - t0:.0f}s", flush=True)
    p = pd.concat(partes, ignore_index=True)
    for c in p.select_dtypes("float64").columns:
        p[c] = p[c].astype("float32")
    p.to_parquet(SAIDA / "passes_360.parquet", index=False, compression="zstd", compression_level=19)
    t = por_time(p)
    t.to_parquet(SAIDA / "time_partida_360.parquet", index=False, compression="zstd", compression_level=19)
    # validação: o passe que termina no espaço da defesa erra muito mais?
    v = p.dropna(subset=["fim_controlado_defesa"]).groupby("fim_controlado_defesa").certo.agg(["size", "mean"])
    print("\nValidação: % de passes certos pelo dono do espaço onde o passe termina")
    print((v.assign(mean=lambda x: (100 * x["mean"]).round(1))).rename(columns={"size": "passes", "mean": "% certos"}).to_string())
    e = p[p.enfiada].copy()
    if len(e):
        e["buraco"] = pd.cut(e.maior_buraco_m, [0, 8, 12, 16, 99], labels=["até 8 m", "8-12 m", "12-16 m", "16 m+"])
        print("\nEnfiadas: % certas pelo maior buraco da linha")
        print(e.groupby("buraco", observed=True).certo.agg(["size", "mean"]).assign(mean=lambda x: (100 * x["mean"]).round(1)).to_string())
    print("\n", p[["linha_altura_m", "linha_largura_m", "bloco_comprimento_m", "maior_buraco_m", "cobertura_atras_pct"]].describe().round(1).to_string())
    print(f"\npasses: {len(p):,} | times-partida: {len(t):,} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
