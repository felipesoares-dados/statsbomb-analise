"""Passo 3 (camada 3 - pronto para consumo): eventos limpos + colunas de análise.

Colunas novas (todas em metros; o campo StatsBomb já vem orientado para o ataque de quem faz a ação):
  mandante                 True se o time do evento é o mandante (nulo nas 274 partidas sem ficha)
  placar_time / placar_adv gols de cada lado ANTES do evento (gol contra conta para quem se beneficia;
                           disputa de pênaltis, período 5, não conta)
  saldo_no_momento         placar_time - placar_adv
  placar_casa / placar_fora placar mandante x visitante antes do evento (-1 sem ficha da partida)
  relogio_s                minuto*60 + segundo (relógio do jogo, como game_clock da aula)
  dist_gol_jd              distância ao gol na unidade original (jardas)
  game_state               "ganhando" / "empatando" / "perdendo" (categórica)
  dist_gol_m               distância euclidiana do local do evento ao centro do gol adversário
  dist_gol_fim_m           idem para o ponto final de passe / condução
  na_area / para_area      evento dentro da área / passe ou condução que termina na área adversária
  entrada_area             começa fora e termina dentro da área (passe ou condução)
  passe_certo              passe sem outcome (a StatsBomb só grava outcome quando o passe falha)
  passe_progressivo        True/False em todo passe de bola rolando (regra Wyscout, abaixo)
  passe_progressivo_certo  progressivo e certo
  conducao_progressiva     mesma regra aplicada às conduções (Carry)
  xa_chute                 xG do chute que o passe gerou (0 se não gerou chute) = xA "observado"
  jogador_apelido          apelido da escalação (ex.: "Pedri"), ou o nome completo se não houver

Regra do progressivo (Wyscout, convertida para metros): o passe aproxima a bola do gol em pelo menos
  30 m se começa e termina no próprio campo, 15 m se cruza o meio-campo, 10 m se começa e termina
  no campo adversário. Só bola rolando (exclui escanteio, falta, tiro de meta, lateral e saída).

Também gera:
  jogador_partida.parquet   minutos e totais por jogador por partida
  jogador_temporada.parquet totais e valores por 90 minutos por jogador por temporada
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sb_comum import CAMPO_X_M, CAMPO_Y_M, CONSUMO, ESCALA_X, ESCALA_Y, LIMPOS

ZSTD = dict(compression="zstd", compression_level=19)
GOL_X, GOL_Y = CAMPO_X_M, CAMPO_Y_M / 2                  # 109,73 m ; 36,58 m
MEIO_X = CAMPO_X_M / 2                                    # 54,86 m
AREA_X, AREA_Y0, AREA_Y1 = 102 * ESCALA_X, 18 * ESCALA_Y, 62 * ESCALA_Y  # 93,27 ; 16,46 ; 56,69 m
BOLA_PARADA = {"Corner", "Free Kick", "Goal Kick", "Throw-in", "Kick Off"}
PARTIDAS_POR_BLOCO = 25


def na_area(x, y):
    """Grande área adversária, como no código da aula: x > 102 e 18 <= y <= 62 (jardas)."""
    return (x > AREA_X) & (y >= AREA_Y0) & (y <= AREA_Y1)


def progressivo(x0, y0, x1, y1):
    d0 = np.hypot(GOL_X - x0, GOL_Y - y0)
    d1 = np.hypot(GOL_X - x1, GOL_Y - y1)
    ganho = d0 - d1
    proprio0, proprio1 = x0 < MEIO_X, x1 < MEIO_X
    limite = np.where(proprio0 & proprio1, 30.0, np.where(proprio0 != proprio1, 15.0, 10.0))
    return (ganho >= limite) & np.isfinite(ganho)


def placar(df: pd.DataFrame) -> pd.DataFrame:
    """Placar antes de cada evento, do ponto de vista do time do evento."""
    tipo = df["type_name"].astype(str)
    gol = (((tipo == "Shot") & (df["shot_outcome_name"].astype(str) == "Goal")) | (tipo == "Own Goal For")) \
        & (df["period"] < 5)
    out_time = np.zeros(len(df), dtype="int16")
    out_adv = np.zeros(len(df), dtype="int16")
    pos = 0
    for _, g in df.groupby("match_id", sort=False):
        times = g["team_id"].to_numpy()
        gm = gol.loc[g.index].to_numpy()
        ids = pd.unique(times[~pd.isna(times)])
        acum = {t: np.cumsum(gm & (times == t)) - (gm & (times == t)) for t in ids}  # antes do evento
        total = sum(acum.values()) if acum else np.zeros(len(g), int)
        meu = np.zeros(len(g), int)
        for t in ids:
            meu = np.where(times == t, acum[t], meu)
        out_time[pos:pos + len(g)] = meu
        out_adv[pos:pos + len(g)] = total - meu
        pos += len(g)
    df["placar_time"], df["placar_adv"] = out_time, out_adv
    df["saldo_no_momento"] = (df["placar_time"] - df["placar_adv"]).astype("int16")
    df["game_state"] = pd.Categorical(
        np.select([df["saldo_no_momento"] > 0, df["saldo_no_momento"] < 0], ["ganhando", "perdendo"], "empatando"),
        categories=["perdendo", "empatando", "ganhando"], ordered=True)
    return df


def enriquecer(df: pd.DataFrame, partidas: pd.DataFrame, apelidos: pd.Series) -> pd.DataFrame:
    df = df.sort_values(["match_id", "period", "index"]).reset_index(drop=True)
    tipo = df["type_name"].astype(str)
    # mandante / visitante
    casa = df["match_id"].map(partidas["home_team_id"])
    df["mandante"] = pd.array(np.where(casa.isna(), None, df["team_id"] == casa), dtype="boolean")
    df["lado_time"] = pd.Categorical(np.where(casa.isna(), None, np.where(df["team_id"] == casa, "home", "away")),
                                     categories=["home", "away"])
    # adversário: o outro time da partida (vale também para as partidas sem ficha)
    times = df.dropna(subset=["team_id"]).drop_duplicates(["match_id", "team_id"])[["match_id", "team_id", "team_name"]]
    par = times.merge(times, on="match_id", suffixes=("", "_adv"))
    par = par[par["team_id"] != par["team_id_adv"]].drop_duplicates(["match_id", "team_id"])
    df = df.merge(par[["match_id", "team_id", "team_name_adv"]].rename(columns={"team_name_adv": "adversario"}),
                  on=["match_id", "team_id"], how="left")
    df["adversario"] = df["adversario"].astype("category")
    df = placar(df)
    # placar visto de fora (mandante x visitante), como home_goals / away_goals da aula
    m = df["mandante"].fillna(False).to_numpy()
    df["placar_casa"] = np.where(m, df["placar_time"], df["placar_adv"]).astype("int16")
    df["placar_fora"] = np.where(m, df["placar_adv"], df["placar_time"]).astype("int16")
    df.loc[df["mandante"].isna(), ["placar_casa", "placar_fora"]] = -1  # partida sem ficha: lado desconhecido
    df["relogio_s"] = (df["minute"].astype("int32") * 60 + df["second"]).astype("int32")  # game_clock da aula
    # distâncias e área
    x, y = df["location_x_m"], df["location_y_m"]
    fx = df["pass_end_location_x_m"].fillna(df["carry_end_location_x_m"])
    fy = df["pass_end_location_y_m"].fillna(df["carry_end_location_y_m"])
    df["dist_gol_m"] = np.hypot(GOL_X - x, GOL_Y - y).astype("float32")
    df["dist_gol_jd"] = np.hypot(120 - df["location_x"], 40 - df["location_y"]).astype("float32")  # unidade original
    df["dist_gol_fim_m"] = np.hypot(GOL_X - fx, GOL_Y - fy).astype("float32")
    movimento = tipo.isin(["Pass", "Carry"])
    df["na_area"] = pd.array(np.where(x.isna(), None, na_area(x, y)), dtype="boolean")
    # para_area (to_box da aula): passe que NÃO é cruzamento, começa fora e termina dentro da área
    ini_area, fim_area = na_area(x, y), na_area(df["pass_end_location_x_m"], df["pass_end_location_y_m"])
    sem_cruz = ~df["pass_cross"].fillna(False).astype(bool)
    df["para_area"] = pd.array(np.where(tipo == "Pass", sem_cruz & ~ini_area & fim_area, None), dtype="boolean")
    df["entrada_area"] = pd.array(np.where(movimento, na_area(fx, fy) & ~na_area(x, y), None), dtype="boolean")
    # passes
    passe = tipo == "Pass"
    rolando = passe & ~df["pass_type_name"].astype(str).isin(BOLA_PARADA)
    certo = df["pass_outcome_name"].isna()
    prog = progressivo(x, y, df["pass_end_location_x_m"], df["pass_end_location_y_m"])
    df["passe_certo"] = pd.array(np.where(passe, certo, None), dtype="boolean")
    df["passe_progressivo"] = pd.array(np.where(passe, rolando & prog, None), dtype="boolean")
    df["passe_progressivo_certo"] = pd.array(np.where(passe, rolando & prog & certo, None), dtype="boolean")
    conducao = tipo == "Carry"
    progc = progressivo(x, y, df["carry_end_location_x_m"], df["carry_end_location_y_m"])
    df["conducao_progressiva"] = pd.array(np.where(conducao, progc, None), dtype="boolean")
    # pré-assistência (second assist, aula de métricas avançadas): o passe certo anterior do mesmo time,
    # na mesma posse, que chegou ao jogador que deu o passe para o chute / gol
    pc = df[passe & certo].sort_values(["match_id", "period", "index"])
    grp = pc.groupby(["match_id", "possession", "team_id"], sort=False)
    anterior = pd.DataFrame({"id_ant": grp["id"].shift(1), "rec_ant": grp["pass_recipient_id"].shift(1)})
    chave = pc["pass_shot_assist"].fillna(False) | pc["pass_goal_assist"].fillna(False)
    ok = chave & (anterior["rec_ant"] == pc["player_id"])
    pre_chute = set(anterior.loc[ok, "id_ant"])
    pre_gol = set(anterior.loc[ok & pc["pass_goal_assist"].fillna(False), "id_ant"])
    df["pre_assistencia"] = pd.array(np.where(passe, df["id"].isin(pre_gol), None), dtype="boolean")
    df["pre_passe_para_chute"] = pd.array(np.where(passe, df["id"].isin(pre_chute), None), dtype="boolean")
    # xA observado: xG do chute gerado pelo passe
    xg = df.loc[tipo == "Shot"].set_index("id")["shot_statsbomb_xg"]
    xa = df["pass_assisted_shot_id"].map(xg)
    df["xa_chute"] = np.where(passe, xa.fillna(0), np.nan).astype("float32")
    df["jogador_apelido"] = df["player_id"].map(apelidos).fillna(df["player_name"].astype(str)).where(
        df["player_id"].notna()).astype("category")
    return df


def minutos_jogados(pos: pd.DataFrame, fim_partida: pd.Series) -> pd.DataFrame:
    """Minutos por jogador e partida a partir das posições da escalação (from/to em mm:ss do relógio).

    As linhas de troca de posição às vezes trazem horários inconsistentes (ex.: saída/volta por lesão
    registrada como 115:32 -> 28:11). Por isso: entrada = menor 'from'; saída = 'to' da linha que
    termina em substituição ou expulsão; quem não saiu joga até o fim (sem a disputa de pênaltis).
    """
    def mm(s):
        p = s.astype(str).str.split(":", expand=True)   # bloco em que todos os "to" são vazios vira uma coluna só
        seg = pd.to_numeric(p[1], errors="coerce") if 1 in p.columns else 0
        return pd.to_numeric(p[0], errors="coerce") + seg / 60
    pos = pos.assign(ini=mm(pos["from"]), fim=mm(pos["to"]))
    motivo = pos["end_reason"].astype(str)
    saiu = motivo.str.contains("Substitution - Off|Sent Off|Red Card|Second Yellow", regex=True)
    chave = ["match_id", "team_id", "player_id"]
    ini = pos.groupby(chave)["ini"].min()
    sai = pos[saiu].groupby(chave)["fim"].max()
    fim = sai.reindex(ini.index)
    fim = fim.fillna(pd.Series(ini.index.get_level_values("match_id").map(fim_partida), index=ini.index))
    return (fim - ini).clip(lower=0).rename("minutos").reset_index()


METRICAS = ["passes", "passes_certos", "passes_progressivos", "passes_progressivos_certos", "passes_para_area",
            "passes_longos", "cruzamentos", "conducoes_progressivas", "entradas_area", "chutes", "gols", "xg",
            "xa_chute", "assistencias", "passes_para_chute", "pressoes", "recuperacoes", "interceptacoes",
            "dribles", "dribles_certos", "gols_empate", "gols_desempate", "gols_decisivos",
            "grandes_chances", "grandes_chances_criadas", "pre_assistencias", "pre_passes_para_chute",
            "assistencias_decisivas", "duelos_aereos", "duelos_aereos_ganhos",
            "acoes_com_bola", "soma_x_acoes_m"]
GRANDE_CHANCE_XG = 0.2  # mesmo corte do exemplo da aula
COM_BOLA = ["Pass", "Carry", "Shot", "Dribble"]


def jogador_partida(df: pd.DataFrame, por: list[str] | None = None) -> pd.DataFrame:
    df = df[df["period"] < 5]  # disputa de pênaltis não é jogo jogado: fora de gols, chutes e xG
    tipo = df["type_name"].astype(str)
    chute = tipo == "Shot"
    passe = tipo == "Pass"
    gol = chute & (df["shot_outcome_name"].astype(str) == "Goal") & (df["period"] < 5)
    aereo_ganho = (df["pass_aerial_won"].fillna(False) | df["clearance_aerial_won"].fillna(False)
                   | df["shot_aerial_won"].fillna(False) | df["miscontrol_aerial_won"].fillna(False))
    aereo_perdido = (tipo == "Duel") & (df["duel_type_name"].astype(str) == "Aerial Lost")
    com_bola = tipo.isin(COM_BOLA) & df["location_x_m"].notna()
    g = df.assign(
        passes=passe,
        passes_certos=df["passe_certo"].fillna(False),
        passes_progressivos=df["passe_progressivo"].fillna(False),
        passes_progressivos_certos=df["passe_progressivo_certo"].fillna(False),
        passes_para_area=passe & df["para_area"].fillna(False),
        passes_longos=passe & (df["pass_length_m"] >= 32),  # 35 jardas, corte usual de passe longo
        cruzamentos=df["pass_cross"].fillna(False),
        conducoes_progressivas=df["conducao_progressiva"].fillna(False),
        entradas_area=df["entrada_area"].fillna(False),
        chutes=chute,
        gols=gol,
        xg=df["shot_statsbomb_xg"].where(chute, 0).fillna(0),
        xa_chute=df["xa_chute"].fillna(0),
        assistencias=df["pass_goal_assist"].fillna(False),
        passes_para_chute=df["pass_shot_assist"].fillna(False) | df["pass_goal_assist"].fillna(False),
        pressoes=tipo == "Pressure",
        recuperacoes=tipo == "Ball Recovery",
        interceptacoes=tipo == "Interception",
        dribles=tipo == "Dribble",
        dribles_certos=(tipo == "Dribble") & (df["dribble_outcome_name"].astype(str) == "Complete"),
        # gol decisivo: muda o resultado. O placar do evento é o de ANTES do chute, então
        # empate = saía perdendo por 1; desempate = estava empatado (a aula só conta o desempate)
        gols_empate=gol & (df["saldo_no_momento"] == -1),
        gols_desempate=gol & (df["saldo_no_momento"] == 0),
        gols_decisivos=gol & df["saldo_no_momento"].isin([-1, 0]),
        grandes_chances=chute & (df["shot_statsbomb_xg"] >= GRANDE_CHANCE_XG),          # chutes com xG >= 0,2
        grandes_chances_criadas=passe & (df["xa_chute"] >= GRANDE_CHANCE_XG),          # passes que geraram uma
        # assistência para gol que empata ou desempata (o placar no passe é o mesmo de antes do chute)
        assistencias_decisivas=df["pass_goal_assist"].fillna(False) & df["saldo_no_momento"].isin([-1, 0]) & (df["period"] < 5),
        # duelo aéreo: ganho = marcado em passe, afastamento, chute ou domínio; perdido = Duel "Aerial Lost"
        duelos_aereos=aereo_ganho | aereo_perdido,
        duelos_aereos_ganhos=aereo_ganho,
        pre_assistencias=df["pre_assistencia"].fillna(False),
        pre_passes_para_chute=df["pre_passe_para_chute"].fillna(False),
        acoes_com_bola=com_bola,                       # para a altura média (soma_x / ações)
        soma_x_acoes_m=df["location_x_m"].where(com_bola, 0).fillna(0),
    )
    chave = ["match_id", "team_id", "player_id"] + (por or [])
    return g[g["player_id"].notna()].groupby(chave, as_index=False, observed=True)[METRICAS].sum()


# ------------------------------------------------ minutos em cada game state
INICIO_RELOGIO = {1: 0.0, 2: 45.0, 3: 90.0, 4: 105.0}


def minutos_por_estado(df: pd.DataFrame, pos: pd.DataFrame) -> pd.DataFrame:
    """Minutos que cada jogador passou em campo perdendo / empatando / ganhando.

    O relógio da StatsBomb reinicia em 45 no 2º tempo (acréscimos do 1º tempo se sobrepõem), então
    o tempo vira contínuo: duração real de cada período (último evento) somada em sequência.
    Entrada/saída do jogador vêm da escalação (mesma regra de minutos_jogados); as mudanças de
    estado vêm dos gols (gol contra conta para quem se beneficia; pênaltis da disputa não contam).
    """
    ev = df[df["period"] < 5]
    relogio = ev["minute"] + ev["second"] / 60
    ini_p = ev["period"].map(INICIO_RELOGIO)
    dur = (relogio - ini_p).groupby([ev["match_id"], ev["period"]]).max().clip(lower=0)
    offs = (dur.groupby(level=0).cumsum() - dur).to_dict()
    total = dur.groupby(level=0).sum().to_dict()

    def cont(m, per, clk):
        if (m, per) not in offs or pd.isna(clk):
            return np.nan
        return offs[(m, per)] + clk - INICIO_RELOGIO.get(per, 0)

    tipo = ev["type_name"].astype(str)
    gol = ((tipo == "Shot") & (ev["shot_outcome_name"].astype(str) == "Goal")) | (tipo == "Own Goal For")
    gols = ev[gol]
    gols_t = {m: sorted((cont(m, p, c), t) for p, c, t in zip(g["period"], g["minute"] + g["second"] / 60, g["team_id"]))
              for m, g in gols.groupby("match_id")}

    def mm(x):
        try:
            a, b = str(x).split(":")
            return int(a) + int(b) / 60
        except ValueError:
            return np.nan

    saida_motivo = "Substitution - Off|Sent Off|Red Card|Second Yellow"
    linhas = []
    for (m, t, j), g in pos.groupby(["match_id", "team_id", "player_id"]):
        if m not in total:
            continue
        g = g.assign(f=g["from"].map(mm), tt=g["to"].map(mm))
        r0 = g.sort_values(["from_period", "f"]).iloc[0]
        ini = cont(m, int(r0["from_period"]), r0["f"])
        saiu = g[g["end_reason"].astype(str).str.contains(saida_motivo, regex=True)]
        if len(saiu):
            r1 = saiu.sort_values(["to_period", "tt"]).iloc[-1]
            fim = cont(m, int(r1["to_period"]), r1["tt"]) if pd.notna(r1["to_period"]) else total[m]
        else:
            fim = total[m]
        ini = 0.0 if pd.isna(ini) else max(0.0, ini)
        fim = total[m] if pd.isna(fim) else min(total[m], fim)
        if fim <= ini:
            continue
        marcas = [x for x in gols_t.get(m, []) if pd.notna(x[0])]
        cortes = [ini] + [x[0] for x in marcas if ini < x[0] < fim] + [fim]
        for a, b in zip(cortes[:-1], cortes[1:]):
            pro = sum(1 for x in marcas if x[0] <= a and x[1] == t)
            contra = sum(1 for x in marcas if x[0] <= a and x[1] != t)
            estado = "ganhando" if pro > contra else "perdendo" if pro < contra else "empatando"
            linhas.append((m, t, j, estado, b - a))
    out = pd.DataFrame(linhas, columns=["match_id", "team_id", "player_id", "game_state", "minutos"])
    return out.groupby(["match_id", "team_id", "player_id", "game_state"], as_index=False)["minutos"].sum()


def comparar_game_state(gs: pd.DataFrame, minimo=90.0) -> pd.DataFrame:
    """O jogador muda quando o time está perdendo? Perdendo x não perdendo (empatando + ganhando).

    Para cada métrica de contagem: valor por 90 em cada situação e um teste de taxas (dado o total de
    ações, a fração que caiu no tempo "perdendo" deveria ser a fração de minutos perdendo; z = desvio
    padronizado dessa binomial). |z| >= 1,96 ~ diferença improvável de ser só acaso (sem correção para
    muitas comparações: tratar como pista, não prova). Só calcula com >= `minimo` minutos em cada lado.
    """
    chave = ["competition_id", "season_id", "player_id"]
    gs = gs.assign(lado=np.where(gs["game_state"].astype(str) == "perdendo", "perdendo", "nao_perdendo"))
    soma = gs.groupby(chave + ["lado"], observed=True)[METRICAS + ["minutos"]].sum().unstack("lado")
    out = pd.DataFrame(index=soma.index)
    mp, mn = soma[("minutos", "perdendo")].fillna(0), soma[("minutos", "nao_perdendo")].fillna(0)
    out["minutos_perdendo"], out["minutos_nao_perdendo"] = mp, mn
    ok = (mp >= minimo) & (mn >= minimo)
    frac = mp / (mp + mn)
    for c in METRICAS:
        if c == "soma_x_acoes_m":
            continue
        cp, cn = soma[(c, "perdendo")].fillna(0), soma[(c, "nao_perdendo")].fillna(0)
        out[f"{c}_p90_perdendo"] = (cp / mp * 90).where(ok)
        out[f"{c}_p90_nao_perdendo"] = (cn / mn * 90).where(ok)
        n = cp + cn
        z = (cp - n * frac) / np.sqrt(n * frac * (1 - frac))
        out[f"{c}_z"] = z.where(ok & (n >= 5))
    xp = soma[("soma_x_acoes_m", "perdendo")] / soma[("acoes_com_bola", "perdendo")]
    xn = soma[("soma_x_acoes_m", "nao_perdendo")] / soma[("acoes_com_bola", "nao_perdendo")]
    out["altura_media_m_perdendo"], out["altura_media_m_nao_perdendo"] = xp.where(ok), xn.where(ok)
    out["altura_dif_m"] = (xp - xn).where(ok)
    return out.astype("float32").reset_index()


def esquema_consumo(limpo: pa.Schema, novo: pa.Schema) -> pa.Schema:
    """Mantém os tipos leves da camada limpa (o pandas transforma int com nulo em float64) e
    deixa as colunas novas leves: float64 -> float32, textos/categorias -> dicionário."""
    campos = []
    for f in novo:
        if f.name in limpo.names:
            campos.append(limpo.field(f.name))
        elif pa.types.is_floating(f.type):
            campos.append(pa.field(f.name, pa.float32()))
        elif pa.types.is_dictionary(f.type) or pa.types.is_string(f.type) or pa.types.is_large_string(f.type):
            campos.append(pa.field(f.name, pa.dictionary(pa.int32(), pa.string())))
        else:
            campos.append(f)
    return pa.schema(campos)


def numerico(d: pd.DataFrame) -> pd.DataFrame:
    """Blocos diferentes podem trazer a mesma contagem como bool e como int (coluna object): vira número."""
    for c in d.columns:
        if c != "game_state" and d[c].dtype == object:
            d[c] = pd.to_numeric(d[c].astype("float64"), errors="coerce")
    return d


def main():
    partidas = pd.read_parquet(LIMPOS / "partidas.parquet").set_index("match_id")
    esc = pd.read_parquet(LIMPOS / "escalacoes.parquet")
    apelidos = esc.dropna(subset=["player_nickname"]).drop_duplicates("player_id").set_index("player_id")["player_nickname"].astype(str)
    pos = pd.read_parquet(LIMPOS / "escalacoes_posicoes.parquet")
    destino = CONSUMO / "eventos"
    destino.mkdir(parents=True, exist_ok=True)
    resumo, resumo_gs, t0 = [], [], time.time()
    parcial = CONSUMO / "_parcial"          # retomada: temporada já feita não é refeita
    parcial.mkdir(parents=True, exist_ok=True)
    for arq in sorted((LIMPOS / "eventos").glob("*.parquet")):
        fjp, fgs = parcial / f"{arq.stem}_jp.parquet", parcial / f"{arq.stem}_gs.parquet"
        if fjp.exists() and fgs.exists() and (destino / arq.name).exists():
            resumo.append(pd.read_parquet(fjp))
            resumo_gs.append(pd.read_parquet(fgs))
            continue
        n_jp, n_gs = len(resumo), len(resumo_gs)
        mids = pq.read_table(arq, columns=["match_id"]).column("match_id").unique().to_pylist()
        escritor = None
        for i in range(0, len(mids), PARTIDAS_POR_BLOCO):
            bloco = mids[i:i + PARTIDAS_POR_BLOCO]
            df = pq.read_table(arq, filters=[("match_id", "in", bloco)]).to_pandas()
            df = enriquecer(df, partidas, apelidos)
            normal = df["period"] < 5  # sem a disputa de pênaltis
            fim = (df["minute"] + df["second"] / 60)[normal].groupby(df.loc[normal, "match_id"]).max()
            jp = jogador_partida(df).merge(minutos_jogados(pos[pos["match_id"].isin(bloco)], fim),
                                           on=["match_id", "team_id", "player_id"], how="outer")
            resumo.append(jp)
            gsm = minutos_por_estado(df, pos[pos["match_id"].isin(bloco)])
            gse = jogador_partida(df, por=["game_state"])
            gse["game_state"] = gse["game_state"].astype(str)
            resumo_gs.append(gse.merge(gsm, on=["match_id", "team_id", "player_id", "game_state"], how="outer"))
            tab = pa.Table.from_pandas(df, preserve_index=False)
            if escritor is None:
                esquema = esquema_consumo(pq.read_schema(arq), tab.schema)
                escritor = pq.ParquetWriter(destino / arq.name, esquema, **ZSTD)
            escritor.write_table(tab.select(esquema.names).cast(esquema))
            del df, tab
        escritor.close()
        numerico(pd.concat(resumo[n_jp:], ignore_index=True)).to_parquet(fjp, index=False)
        numerico(pd.concat(resumo_gs[n_gs:], ignore_index=True)).to_parquet(fgs, index=False)
        print(f"{arq.stem}: {len(mids)} partidas | {time.time()-t0:.0f}s", flush=True)
    jp = pd.concat(resumo, ignore_index=True)
    for c in ("match_id", "team_id", "player_id"):
        jp[c] = jp[c].astype("int32")
    num = jp.columns.difference(["match_id", "team_id", "player_id"])
    jp[num] = jp[num].fillna(0)
    jp = jp.merge(partidas[["competition_id", "season_id"]], left_on="match_id", right_index=True, how="left")
    jp = jp.merge(esc[["match_id", "player_id", "player_name", "player_nickname"]].drop_duplicates(["match_id", "player_id"]),
                  on=["match_id", "player_id"], how="left")
    for c in num:
        jp[c] = jp[c].astype("float32") if c in ("xg", "xa_chute", "minutos", "soma_x_acoes_m") else jp[c].astype("int32")
    jp.to_parquet(CONSUMO / "jogador_partida.parquet", index=False, **ZSTD)
    # temporada: totais e por 90
    chave = ["competition_id", "season_id", "player_id"]
    tot = jp.groupby(chave, dropna=False, observed=True)[list(num)].sum()
    tot["partidas"] = jp.groupby(chave, dropna=False, observed=True)["match_id"].nunique()
    for c in num.drop("minutos"):
        tot[f"{c}_p90"] = (tot[c] / tot["minutos"] * 90).where(tot["minutos"] >= 1).astype("float32")
    tot["pct_duelos_aereos_ganhos"] = (100 * tot["duelos_aereos_ganhos"] / tot["duelos_aereos"]).where(tot["duelos_aereos"] >= 5).astype("float32")
    for c in num.drop("minutos"):   # por jogo, como na aula (chances_created_pg); o p90 continua sendo o comparável
        tot[f"{c}_pj"] = (tot[c] / tot["partidas"]).astype("float32")
    nomes = jp.drop_duplicates("player_id").set_index("player_id")[["player_name", "player_nickname"]]
    tot = tot.reset_index().merge(nomes, left_on="player_id", right_index=True, how="left")
    tot.to_parquet(CONSUMO / "jogador_temporada.parquet", index=False, **ZSTD)
    # game state: o jogador muda de comportamento quando o time está perdendo?
    gs = pd.concat(resumo_gs, ignore_index=True)
    gs[METRICAS + ["minutos"]] = gs[METRICAS + ["minutos"]].fillna(0)
    for c in ("match_id", "team_id", "player_id"):
        gs[c] = gs[c].astype("int32")
    gs = gs.merge(partidas[["competition_id", "season_id"]], left_on="match_id", right_index=True, how="left")
    gs["game_state"] = pd.Categorical(gs["game_state"], categories=["perdendo", "empatando", "ganhando"], ordered=True)
    for c in METRICAS + ["minutos"]:          # números de verdade (python float em coluna object divide por zero com erro)
        gs[c] = pd.to_numeric(gs[c], errors="coerce").astype("float64")
    chave_gs = ["competition_id", "season_id", "player_id", "game_state"]
    gst = gs.groupby(chave_gs, dropna=False, observed=True)[METRICAS + ["minutos"]].sum()
    for c in METRICAS:
        if c != "soma_x_acoes_m":
            gst[f"{c}_p90"] = (gst[c] / gst["minutos"] * 90).where(gst["minutos"] >= 1).astype("float32")
    gst["altura_media_m"] = (gst["soma_x_acoes_m"] / gst["acoes_com_bola"]).astype("float32")
    gst = gst.reset_index().merge(nomes, left_on="player_id", right_index=True, how="left")
    gst.to_parquet(CONSUMO / "jogador_game_state.parquet", index=False, **ZSTD)
    comp = comparar_game_state(gs).merge(nomes, left_on="player_id", right_index=True, how="left")
    comp.to_parquet(CONSUMO / "jogador_muda_quando_perde.parquet", index=False, **ZSTD)
    print(f"jogador_partida {len(jp):,} linhas | jogador_temporada {len(tot):,} | game state {len(gst):,} | "
          f"comparação {len(comp):,} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
