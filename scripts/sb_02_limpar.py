"""Passo 2 (camada 2 - limpeza): JSON bruto -> parquet limpo, 1 tabela por tipo de arquivo.

Regras (todas documentadas em referencias/02_regras_de_limpeza.md):
  R1  Todas as colunas sempre: o esquema vem da varredura completa (passo 1); a coluna existe
      em todo arquivo mesmo quando vazia.
  R2  Colunas com vários dados viram colunas separadas: location [x, y, z] -> _x_m, _y_m, _z_m.
  R3  Jardas -> metros (x 0,9144 nos dois eixos; motivo em sb_comum.py). A coluna original (jardas)
      fica, como no exemplo da aula, e a versão em metros ganha o sufixo _m.
  R4  timestamp "00:12:34.567" -> timestamp_s (segundos dentro do período, float).
  R5  Booleanos que a StatsBomb só grava quando verdadeiros: viram False quando o evento é do
      tipo a que o campo pertence (ex.: pass_cross=False num passe sem cruzamento) e ficam
      nulos quando o campo não se aplica (pass_cross num chute). Campos gerais
      (under_pressure, off_camera, out, counterpress) viram False em todo evento.
  R6  Tipos leves: ids int32, minuto/segundo/período int16, textos repetidos como dicionário
      (category no pandas), números float32.
  R7  Listas de objetos viram tabelas próprias: freeze frame do chute, escalação tática, 360.
  R8  Parquet zstd nível 19, conferido depois de salvo (linhas e colunas batem).

Uso: python sb_02_limpar.py [tudo|partidas|escalacoes|eventos|360|conferir]
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sb_comum import (BRUTOS, ESCALA_EIXO, ESCALA_X, ESCALA_Y, LIMPOS, REFERENCIAS, achatar,
                      ler_json, nome_coluna)

ZSTD = dict(compression="zstd", compression_level=19)
LOTE_EVENTOS = 30_000  # linhas por row group (mantém a RAM baixa: a máquina tem 8 GB)

# prefixo da coluna -> tipo de evento a que pertence (para a regra R5)
PREFIXO_TIPO = {
    "50_50": "50/50", "bad_behaviour": "Bad Behaviour", "ball_receipt": "Ball Receipt*",
    "ball_recovery": "Ball Recovery", "block": "Block", "carry": "Carry", "clearance": "Clearance",
    "dribble": "Dribble", "dribbled_past": "Dribbled Past", "duel": "Duel",
    "foul_committed": "Foul Committed", "foul_won": "Foul Won", "goalkeeper": "Goal Keeper",
    "half_end": "Half End", "half_start": "Half Start", "injury_stoppage": "Injury Stoppage",
    "interception": "Interception", "miscontrol": "Miscontrol", "pass": "Pass",
    "player_off": "Player Off", "pressure": "Pressure", "shot": "Shot",
    "substitution": "Substitution",
}
BOOL_GERAIS = {"under_pressure", "off_camera", "out", "counterpress"}
UUID = {"id", "pass_assisted_shot_id", "shot_key_pass_id"}
# R6 inteiros no menor tipo seguro (faixas da documentação da StatsBomb):
INT8 = {"period", "second"}                      # período 1-5, segundo 0-59
INT16 = {"minute", "index", "possession", "jersey_number"}  # < 32.767
# tactics_formation fica int32: a formação 4-1-2-1-2 é gravada como o número 41212
ENTIDADES = ("player_id", "team_id", "recipient_id", "replacement_id", "match_id",
             "competition_id", "season_id")      # ids de cadastro: int32
# demais *_id são códigos de opção (tipo de evento, padrão de jogo, posição, outcome...): < 200 -> int16


def eh_jarda(col: str) -> bool:
    return "location_" in col or col == "pass_length"


def col_final(col: str) -> str:
    if col == "timestamp":
        return "timestamp_s"
    return col


def em_metros(col: str) -> float:
    """Fator jarda -> metro da coluna de coordenada (pelo eixo no fim do nome)."""
    return ESCALA_EIXO[col[-1]]


def tipo_do_prefixo(col: str) -> str | None:
    for pre in sorted(PREFIXO_TIPO, key=len, reverse=True):
        if col.startswith(pre + "_"):
            return PREFIXO_TIPO[pre]
    return None


# ---------------------------------------------------------------- esquema
def esquema_eventos():
    esq = json.loads((REFERENCIAS / "esquema_eventos.json").read_text(encoding="utf-8"))["colunas"]
    campos, regras_bool = [], {}
    for col, info in esq.items():
        if "." in col:  # campos das listas que viram tabela (freeze frame, lineup)
            continue
        tipos = set(info["tipos"])
        nome = col_final(col)
        if eh_jarda(col):  # R3: mantém a coluna original (jardas) e acrescenta a versão em metros
            campos += [pa.field(col, pa.float32()), pa.field(col + "_m", pa.float32())]
            continue
        if col == "timestamp":
            t = pa.float32()
        elif col == "related_events":
            t = pa.list_(pa.string())
        elif tipos == {"bool"}:
            t = pa.bool_()
            regras_bool[nome] = "geral" if col in BOOL_GERAIS else tipo_do_prefixo(col)
        elif col in UUID:
            t = pa.string()
        elif tipos <= {"int"} and not eh_jarda(col):
            if col in INT8:
                t = pa.int8()
            elif col in INT16 or (col.endswith("_id") and not col.endswith(ENTIDADES)):
                t = pa.int16()
            else:
                t = pa.int32()
        elif tipos <= {"int", "float"}:
            t = pa.float32()
        elif tipos == {"str"}:
            t = pa.dictionary(pa.int32(), pa.string())
        else:  # tipo misto ou lista inesperada: guarda como texto para não perder nada
            t = pa.string()
        campos.append(pa.field(nome, t))
    campos += [pa.field("match_id", pa.int32()), pa.field("competition_id", pa.int16()),
               pa.field("season_id", pa.int16())]  # ids pequenos (< 2.000) na fonte
    return pa.schema(campos), regras_bool


# ---------------------------------------------------------------- partidas
def mapa_partidas():
    """match_id -> (competition_id, season_id) a partir de data/matches."""
    m = {}
    for arq in (BRUTOS / "matches").glob("*/*.json"):
        for p in ler_json(arq):
            m[p["match_id"]] = (p["competition"]["competition_id"], p["season"]["season_id"])
    return m


def limpar_partidas():
    comp = pd.DataFrame([achatar(c)[0] for c in ler_json(BRUTOS / "competitions.json")])
    salvar(comp, LIMPOS / "competicoes.parquet")
    linhas, tecnicos = [], []
    for arq in sorted((BRUTOS / "matches").glob("*/*.json")):
        for p in ler_json(arq):
            for lado in ("home_team", "away_team"):
                for t in p[lado].pop("managers", None) or []:
                    tecnicos.append({"match_id": p["match_id"], "lado": lado.split("_")[0],
                                     "team_id": p[lado][f"{lado}_id"], **achatar(t, "manager")[0]})
            plano = achatar(p)[0]
            for c in ("kick_off",):
                plano[c] = plano.get(c)
            linhas.append(plano)
    df = pd.DataFrame(linhas)
    df["match_date"] = pd.to_datetime(df["match_date"])
    df = tipos_leves(df)
    salvar(df, LIMPOS / "partidas.parquet")
    salvar(tipos_leves(pd.DataFrame(tecnicos)), LIMPOS / "tecnicos_partida.parquet")


def limpar_escalacoes():
    jog, pos, cart = [], [], []
    for arq in sorted((BRUTOS / "lineups").glob("*.json"), key=lambda p: int(p.stem)):
        mid = int(arq.stem)
        for time_ in ler_json(arq):
            for j in time_["lineup"]:
                base = {"match_id": mid, "team_id": time_["team_id"], "team_name": time_["team_name"],
                        "player_id": j["player_id"]}
                for p in j.pop("positions", []) or []:
                    pos.append({**base, **p})
                for c in j.pop("cards", []) or []:
                    cart.append({**base, **c})
                jog.append({**base, **achatar(j)[0]})
    salvar(tipos_leves(pd.DataFrame(jog)), LIMPOS / "escalacoes.parquet")
    salvar(tipos_leves(pd.DataFrame(pos)), LIMPOS / "escalacoes_posicoes.parquet")
    salvar(tipos_leves(pd.DataFrame(cart)), LIMPOS / "escalacoes_cartoes.parquet")


# ---------------------------------------------------------------- eventos
def segundos(ts: pd.Series) -> pd.Series:
    p = ts.str.split(":", expand=True)
    return (p[0].astype("float32") * 3600 + p[1].astype("float32") * 60 + p[2].astype("float32"))


def lote_para_tabela(linhas: list[dict], schema: pa.Schema, regras_bool: dict) -> pa.Table:
    df = pd.DataFrame(linhas)
    for c in list(df.columns):
        if "location_" in c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c + "_m"] = (df[c] * em_metros(c)).round(2)
    if "pass_length" in df:
        df["pass_length"] = pd.to_numeric(df["pass_length"], errors="coerce")
        df["pass_length_m"] = (df["pass_length"] * ESCALA_X).round(2)
    if "timestamp" in df:
        df["timestamp_s"] = segundos(df.pop("timestamp"))
    df = df.reindex(columns=schema.names)  # R1: todas as colunas, mesmo as vazias
    for c, dono in regras_bool.items():
        s = df[c].astype("boolean")
        if dono == "geral":
            s = s.fillna(False)
        elif dono is not None:
            s = s.mask(s.isna() & df["type_name"].eq(dono), False)
        df[c] = s
    for f in schema:
        # coluna de texto/lista vazia no lote inteiro vira float (NaN) no pandas: volta a ser objeto nulo
        nao_numerica = pa.types.is_string(f.type) or pa.types.is_dictionary(f.type) or pa.types.is_list(f.type)
        if nao_numerica and df[f.name].dtype != object:
            df[f.name] = pd.Series([None] * len(df), dtype=object) if df[f.name].isna().all() \
                else df[f.name].astype(object).where(df[f.name].notna(), None)
    for f in schema:
        if pa.types.is_string(f.type) and df[f.name].notna().any():
            df[f.name] = df[f.name].map(lambda v: v if v is None or isinstance(v, str) or v != v else str(v))
    for f in schema:
        if pa.types.is_integer(f.type):
            v = pd.to_numeric(df[f.name], errors="coerce")
            lim = {8: 127, 16: 32_767, 32: 2_147_483_647}[f.type.bit_width]
            if v.notna().any() and v.abs().max() > lim:
                raise ValueError(f"{f.name}: valor {v.abs().max()} não cabe em {f.type}")
    return pa.Table.from_pandas(df, schema=schema, preserve_index=False)


def limpar_eventos():
    schema, regras_bool = esquema_eventos()
    mapa = mapa_partidas()
    por_temporada = defaultdict(list)
    for arq in (BRUTOS / "events").glob("*.json"):
        mid = int(arq.stem)
        # 274 arquivos de eventos não aparecem em data/matches: ficam juntos, sem competição/temporada
        por_temporada[mapa.get(mid, (0, 0))].append(mid)
    destino = LIMPOS / "eventos"
    destino.mkdir(parents=True, exist_ok=True)
    (LIMPOS / "eventos_freeze_frame").mkdir(exist_ok=True)
    taticas = []
    t0, feitos = time.time(), 0
    for (c, s), mids in sorted(por_temporada.items()):
        rotulo = f"{c}_{s}" if c else "sem_partida"
        arq_saida = destino / f"{rotulo}.parquet"
        escritor, ff_linhas, lote = None, [], []
        for mid in sorted(mids):
            arq = BRUTOS / "events" / f"{mid}.json"
            if not arq.exists():
                continue
            for ev in ler_json(arq):
                plano, listas = achatar(ev)
                plano.update(match_id=mid, competition_id=c or None, season_id=s or None)
                lote.append(plano)
                for f in listas.get("shot_freeze_frame", []):
                    linha = {"id": plano["id"], "match_id": mid, **achatar(f)[0]}
                    ff_linhas.append(linha)
                for j in listas.get("tactics_lineup", []):
                    taticas.append({"id": plano["id"], "match_id": mid, "team_id": plano.get("team_id"),
                                    "type_name": plano.get("type_name"),
                                    "tactics_formation": plano.get("tactics_formation"),
                                    **achatar(j)[0]})
            if len(lote) >= LOTE_EVENTOS:
                tab = lote_para_tabela(lote, schema, regras_bool)
                escritor = escritor or pq.ParquetWriter(arq_saida, schema, **ZSTD)
                escritor.write_table(tab)
                lote = []
            feitos += 1
        if lote:
            tab = lote_para_tabela(lote, schema, regras_bool)
            escritor = escritor or pq.ParquetWriter(arq_saida, schema, **ZSTD)
            escritor.write_table(tab)
        if escritor:
            escritor.close()
        if ff_linhas:
            ff = pd.DataFrame(ff_linhas)
            for col in [k for k in ff.columns if "location_" in k]:
                ff[col + "_m"] = (ff[col] * em_metros(col)).round(2)
            salvar(tipos_leves(ff), LIMPOS / "eventos_freeze_frame" / f"{rotulo}.parquet", log=False)
        print(f"{rotulo}: {len(mids)} partidas | total {feitos} | {time.time()-t0:.0f}s", flush=True)
    salvar(tipos_leves(pd.DataFrame(taticas)), LIMPOS / "eventos_taticas.parquet")


# ---------------------------------------------------------------- 360
def limpar_360():
    mapa = mapa_partidas()
    (LIMPOS / "three_sixty").mkdir(parents=True, exist_ok=True)
    por_temporada = defaultdict(list)
    for arq in (BRUTOS / "three-sixty").glob("*.json"):
        por_temporada[mapa.get(int(arq.stem), (0, 0))].append(arq)
    t0 = time.time()
    for (c, s), arqs in sorted(por_temporada.items()):
        quadros, jogadores = [], []
        for arq in sorted(arqs, key=lambda p: int(p.stem)):
            mid = int(arq.stem)
            for q in ler_json(arq):
                va = q.get("visible_area") or []
                quadros.append({"event_uuid": q["event_uuid"], "match_id": mid,
                                "visible_area_m": [round(v * (ESCALA_X if i % 2 == 0 else ESCALA_Y), 2)
                                                   for i, v in enumerate(va)],
                                "n_jogadores_visiveis": len(q.get("freeze_frame") or [])})
                for f in q.get("freeze_frame") or []:
                    x, y = (f.get("location") or [None, None])[:2]
                    jogadores.append({"event_uuid": q["event_uuid"], "match_id": mid,
                                      "teammate": f.get("teammate"), "actor": f.get("actor"),
                                      "keeper": f.get("keeper"),
                                      "location_x": x, "location_y": y,
                                      "location_x_m": None if x is None else round(x * ESCALA_X, 2),
                                      "location_y_m": None if y is None else round(y * ESCALA_Y, 2)})
        q = pd.DataFrame(quadros)
        tq = pa.Table.from_pandas(tipos_leves(q.drop(columns="visible_area_m")), preserve_index=False)
        tq = tq.append_column("visible_area_m", pa.array(q["visible_area_m"], pa.list_(pa.float32())))
        pq.write_table(tq, LIMPOS / "three_sixty" / f"quadros_{c}_{s}.parquet", **ZSTD)
        salvar(tipos_leves(pd.DataFrame(jogadores)), LIMPOS / "three_sixty" / f"jogadores_{c}_{s}.parquet", log=False)
        print(f"360 {c}_{s}: {len(arqs)} partidas, {len(q):,} quadros, {len(jogadores):,} posições | {time.time()-t0:.0f}s", flush=True)
        del quadros, jogadores, q, tq


# ---------------------------------------------------------------- utilitários
def tipos_leves(df: pd.DataFrame) -> pd.DataFrame:
    """R6: inteiros no menor tipo, float32, textos repetidos como category."""
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype):
            continue
        if pd.api.types.is_integer_dtype(s):
            df[c] = pd.to_numeric(s, downcast="integer")
        elif pd.api.types.is_float_dtype(s):
            v = s.dropna()
            if len(v) and (v % 1 == 0).all() and v.abs().max() < 2**31:
                df[c] = s.astype("Int32")  # id com vazio: inteiro que aceita nulo
            else:
                df[c] = s.astype("float32")
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            amostra = s.dropna()
            if len(amostra) and amostra.map(lambda v: isinstance(v, bool)).all():
                df[c] = s.astype("boolean")
            elif len(amostra) and amostra.map(lambda v: isinstance(v, str)).all():
                if amostra.nunique() <= max(50, 0.5 * len(amostra)):
                    df[c] = s.astype("category")
    return df


def salvar(df: pd.DataFrame, caminho, log=True):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(caminho, index=False, **ZSTD)
    volta = pq.read_metadata(caminho)
    assert volta.num_rows == len(df) and volta.num_columns == df.shape[1], caminho
    if log:
        print(f"ok {caminho.name}: {len(df):,} linhas x {df.shape[1]} colunas, "
              f"{caminho.stat().st_size/1e6:.1f} MB (conferido)", flush=True)


def conferir():
    """Linhas no parquet = eventos no JSON (por temporada), todas as colunas presentes, ids únicos."""
    schema, _ = esquema_eventos()
    esq = json.loads((REFERENCIAS / "esquema_eventos.json").read_text(encoding="utf-8"))
    total, ids = 0, 0
    tamanhos = 0
    for arq in sorted((LIMPOS / "eventos").glob("*.parquet")):
        md = pq.read_metadata(arq)
        assert pq.read_schema(arq).names == schema.names, arq
        total += md.num_rows
        tamanhos += arq.stat().st_size
        col = pq.read_table(arq, columns=["id"]).column("id")
        ids += len(pa.compute.unique(col))
    print(f"eventos no JSON: {esq['eventos']:,} | no parquet: {total:,} | ids únicos: {ids:,}")
    print(f"colunas por arquivo: {len(schema.names)} | tamanho eventos: {tamanhos/1e9:.2f} GB")
    assert total == esq["eventos"], "faltam eventos"


if __name__ == "__main__":
    passo = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    if passo in ("tudo", "partidas"):
        limpar_partidas()
    if passo in ("tudo", "escalacoes"):
        limpar_escalacoes()
    if passo in ("tudo", "eventos"):
        limpar_eventos()
    if passo in ("tudo", "360"):
        limpar_360()
    if passo in ("tudo", "conferir"):
        conferir()
