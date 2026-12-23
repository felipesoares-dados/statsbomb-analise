"""Consultas SQL nos parquet (DuckDB) e caminhos curtos para as tabelas."""
import duckdb
import pandas as pd

from .config import CONSUMO, LIMPOS

CON = duckdb.connect()

# atalhos usados dentro do SQL: {eventos}, {partidas}, {jogador_temporada} ...
TABELAS = {
    "eventos": f"'{(CONSUMO / 'eventos').as_posix()}/*.parquet'",
    "partidas": f"'{(LIMPOS / 'partidas.parquet').as_posix()}'",
    "jogador_temporada": f"'{(CONSUMO / 'jogador_temporada.parquet').as_posix()}'",
    "jogador_partida": f"'{(CONSUMO / 'jogador_partida.parquet').as_posix()}'",
}


def sql(consulta: str) -> pd.DataFrame:
    """Roda uma consulta SQL nos parquet e devolve um DataFrame. Use {eventos}, {partidas}... no lugar do caminho."""
    return CON.sql(consulta.format(**TABELAS)).df()
