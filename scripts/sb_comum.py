"""Funções comuns da limpeza dos dados abertos da StatsBomb.

Camadas (aula de camadas de dados, opção 3 "por nível de consumo"):
  1. brutos  -> futebol/open-data/data (JSON original, não é alterado)
  2. limpos  -> dados/limpos  (1 tabela por tipo de arquivo, todas as colunas, metros, tipos leves)
  3. consumo -> dados/consumo (colunas de análise: game state, mandante, área, distância, progressivo, xA)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PROJETO = Path(__file__).resolve().parents[1]
# cópia do repositório statsbomb/open-data; para usar outra pasta, defina a variável de ambiente STATSBOMB_DATA
BRUTOS = Path(os.environ.get("STATSBOMB_DATA", PROJETO.parents[1] / "futebol" / "open-data" / "data"))
LIMPOS = PROJETO / "dados" / "limpos"
CONSUMO = PROJETO / "dados" / "consumo"
REFERENCIAS = PROJETO / "referencias"

CAMPO_X_JD, CAMPO_Y_JD = 120.0, 80.0  # campo StatsBomb em jardas (documentação, Apêndice 2)
# Conversão isotrópica (1 jarda = 0,9144 m) nos dois eixos. Comparado ao exemplo da aula (reescalar
# para 105 x 68): as marcações da StatsBomb são em jardas reais (área de 18 jd = 16,46 m, real 16,5 m;
# largura 44 jd = 40,2 m, real 40,3 m). Reescalar x e y com fatores diferentes encolheria a área
# (15,75 x 37,4 m) e distorceria ângulos e distâncias, que importam para xG, xA e distância ao gol.
# O campo fica com 109,7 x 73,2 m, dentro da faixa oficial FIFA (100-110 x 64-75 m).
JARDA_EM_METROS = 0.9144
ESCALA_X = ESCALA_Y = JARDA_EM_METROS
CAMPO_X_M, CAMPO_Y_M = CAMPO_X_JD * JARDA_EM_METROS, CAMPO_Y_JD * JARDA_EM_METROS
ESCALA_EIXO = {"x": ESCALA_X, "y": ESCALA_Y, "z": JARDA_EM_METROS}

# listas que viram tabelas próprias (uma linha por item) em vez de colunas
LISTAS_TABELA = {"shot_freeze_frame", "tactics_lineup"}


ARQUIVOS_REMENDADOS: dict = {}   # arquivo -> itens descartados (lista vai para o log)


def ler_json(caminho: Path):
    with open(caminho, encoding="utf-8") as f:
        texto = f.read()
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        return _salvar_itens(caminho, texto)


def _salvar_itens(caminho: Path, texto: str):
    """Arquivo quebrado (ex.: three-sixty/3845506.json vem corrompido do próprio repositório da StatsBomb):
    lê item a item da lista e descarta só os itens que não fecham. Registra quantos foram perdidos."""
    import re
    partes = re.split(r"(?=\{\s*\"(?:event_uuid|id)\"\s*:)", texto)
    itens, perdidos = [], 0
    for p in partes[1:]:
        p = p.strip().rstrip("]").strip().rstrip(",").strip()
        try:
            itens.append(json.loads(p))
        except json.JSONDecodeError:
            perdidos += 1
    ARQUIVOS_REMENDADOS[str(caminho)] = perdidos
    print(f"  aviso: {caminho.name} quebrado; aproveitados {len(itens)} itens, descartados {perdidos}", flush=True)
    return itens


def nome_coluna(prefixo: str, chave: str) -> str:
    k = chave.replace("-", "_").replace(" ", "_").replace("/", "_").lower()
    if not prefixo or k.startswith(prefixo + "_"):
        return k  # evita home_team_home_team_id / competition_competition_id
    return f"{prefixo}_{k}"


def achatar(evento: dict, prefixo: str = "", saida: dict | None = None, listas: dict | None = None):
    """Transforma o JSON aninhado em colunas planas.

    - objeto {id, name}       -> <col>_id, <col>_name
    - location [x, y(, z)]    -> <col>_x, <col>_y, <col>_z  (ainda em jardas aqui)
    - related_events          -> lista de uuid (mantida como lista)
    - freeze_frame / lineup   -> devolvidas em `listas` para virar tabela própria
    """
    if saida is None:
        saida, listas = {}, {}
    for chave, valor in evento.items():
        col = nome_coluna(prefixo, chave)
        if isinstance(valor, dict):
            achatar(valor, col, saida, listas)
        elif isinstance(valor, list):
            if col in LISTAS_TABELA:
                listas[col] = valor
            elif col.endswith("location") and all(isinstance(v, (int, float)) for v in valor):
                for eixo, v in zip("xyz", valor):
                    saida[f"{col}_{eixo}"] = v
            else:
                saida[col] = valor
        else:
            saida[col] = valor
    return saida, listas


def arquivos_eventos():
    return sorted((BRUTOS / "events").glob("*.json"), key=lambda p: int(p.stem))
