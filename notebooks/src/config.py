r"""Caminhos e padrões visuais. Os notebooks rodam com a pasta notebooks\ como diretório atual."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PASTA_PROJETO = Path(__file__).resolve().parents[2]
D = PASTA_PROJETO / "dados"
LIMPOS = D / "limpos"                      # camada 2: uma tabela por tipo de arquivo, metros, tipos leves
CONSUMO = D / "consumo"                    # camada 3: eventos com colunas de análise + tabelas por jogador
REF = PASTA_PROJETO / "referencias"        # regras de limpeza, validação do xA, logs
R = PASTA_PROJETO / "relatorios"
IMAGENS = R / "imagens"

CAMPO_X, CAMPO_Y = 109.73, 73.15           # 120 x 80 jardas em metros (x 0,9144)
AZUL, CINZA, LARANJA = "#1a73e8", "#9aa0a6", "#e8710a"   # série principal, referência, destaque

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e8eaed", "grid.linewidth": 0.8, "font.size": 10})
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
