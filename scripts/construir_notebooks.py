"""Gera os notebooks numerados da pasta notebooks\\. ATENÇÃO: recria os arquivos; se editar um à mão, salve com outro nome.

Os notebooks só LEEM as camadas prontas (dados\\limpos, dados\\consumo) e os resultados de referencias\\.
O modelo de xA é treinado em scripts\\sb_04_xa_modelo.py (precisa de scikit-learn); o notebook mostra e confere o resultado.
Para executar: python -X utf8 -E scripts\\executar_notebooks.py Passo_01
"""
from __future__ import annotations

import json
from pathlib import Path

PASTA = Path(__file__).resolve().parents[1] / "notebooks"
PASTA.mkdir(exist_ok=True)


def md(texto: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": texto.strip("\n").splitlines(keepends=True)}


def py(codigo: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": codigo.strip("\n").splitlines(keepends=True)}


def salvar(nome: str, celulas: list[dict], kernel: str = "python3") -> None:
    rotulo = "Python 3" if kernel == "python3" else f"Python ({kernel})"
    nb = {"cells": celulas, "nbformat": 4, "nbformat_minor": 4,
          "metadata": {"kernelspec": {"display_name": rotulo, "language": "python", "name": kernel},
                       "language_info": {"name": "python"}}}
    (PASTA / nome).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("criado", nome)


INICIO = r"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.auxiliares import sql                       # SQL nos parquet (DuckDB); {eventos}, {partidas}... viram caminhos
from src.config import AZUL, CINZA, LARANJA, CAMPO_X, CAMPO_Y, REF
from src.graficos import campo, salvar_figura
"""

PASSO_01 = [
    md(r"""
# Passo 01 — xA: quanto vale cada passe em chance de gol

**Pergunta:** um passe que não virou chute também cria perigo. Quanto?
O **xA (assistência esperada)** responde dando a cada passe a chance de ele terminar em gol, pelo lugar de onde sai, onde chega e que tipo de passe é.

Este notebook segue as etapas do processo de ciência de dados:

| Etapa | Seção |
|---|---|
| 1. Coleta | origem, licença e volume |
| 2. Limpeza | jardas → metros (com prova), tipos |
| 3. Nulos | o que é vazio de verdade e o que é "não aconteceu" |
| 4. Outliers | valores impossíveis e o erro da 1ª versão do modelo |
| 5. Análise exploratória | onde os passes viram chance |
| 6. Variáveis | o que entra no modelo e por quê |
| 7. Modelo x modelo burro | validação sem vazamento |
| 8. Calibração | o modelo erra para cima ou para baixo? |
| 9. Resultado | ranking de jogadores e conferência |
| 10. Limites | o que o modelo não vê |

Dados: **StatsBomb Open Data**. O treino do modelo está em `scripts/sb_04_xa_modelo.py`; aqui só se lê e confere o resultado.
"""),
    py(INICIO),
    md(r"""
## 1. Coleta

Fonte: repositório público da StatsBomb (`open-data`), baixado com `git clone`. Uso para estudo, citando a StatsBomb; o JSON bruto não é republicado.
Os 16 GB de JSON viraram 1,4 GB de parquet (camada limpa) e depois foram apagados; o git guarda a cópia original.
"""),
    py(r"""
volume = sql('''
SELECT count(DISTINCT match_id) AS partidas,
       count(*) AS eventos,
       count(*) FILTER (WHERE type_name = 'Pass') AS passes,
       count(*) FILTER (WHERE type_name = 'Shot') AS chutes
FROM {eventos}
''')
volume
"""),
    md(r"""
## 2. Limpeza: jardas viram metros

A StatsBomb mede o campo em jardas (120 x 80). Tudo foi multiplicado por **0,9144** nos dois eixos, o que dá um campo de 109,7 x 73,2 m.
O exemplo da aula reescala cada eixo para 105 x 68, com fatores diferentes, e isso entorta distâncias e ângulos.

**Prova:** o pênalti é cobrado a 11 m do gol. Se a conversão estiver certa, a distância média dos pênaltis tem que dar perto de 11.
"""),
    py(r"""
sql('''
SELECT count(*) AS penaltis,
       round(avg(dist_gol_m), 2) AS distancia_media_m,
       round(avg(dist_gol_m) / 0.9144 * 0.875, 2) AS se_usasse_105_por_120
FROM {eventos}
WHERE type_name = 'Shot' AND shot_type_name = 'Penalty' AND period < 5
''')
"""),
    md(r"""
10,91 m ≈ 11 m. A escala 105/120 daria uns 10,4 m: meio metro a menos em toda distância.
"""),
    md(r"""
## 3. Nulos

Na StatsBomb, **vazio quase nunca quer dizer "dado perdido"**. Quer dizer "não aconteceu" ou "é o caso padrão".
Confundir os dois é o erro mais comum com esses dados. A tabela mostra os passes:
"""),
    py(r"""
nulos = sql('''
SELECT round(100 * avg(CASE WHEN pass_outcome_name IS NULL THEN 1 ELSE 0 END), 1) AS pass_outcome_name,
       round(100 * avg(CASE WHEN pass_type_name IS NULL THEN 1 ELSE 0 END), 1) AS pass_type_name,
       round(100 * avg(CASE WHEN pass_technique_name IS NULL THEN 1 ELSE 0 END), 1) AS pass_technique_name,
       round(100 * avg(CASE WHEN pass_body_part_name IS NULL THEN 1 ELSE 0 END), 1) AS pass_body_part_name,
       round(100 * avg(CASE WHEN pass_cross IS NULL THEN 1 ELSE 0 END), 1) AS pass_cross,
       round(100 * avg(CASE WHEN pass_end_location_x_m IS NULL THEN 1 ELSE 0 END), 1) AS pass_end_location_x_m,
       round(100 * avg(CASE WHEN location_x_m IS NULL THEN 1 ELSE 0 END), 1) AS location_x_m
FROM {eventos}
WHERE type_name = 'Pass'
''').T.rename(columns={0: "% vazio"})
nulos["o que o vazio quer dizer"] = [
    "passe CERTO (a StatsBomb só grava o resultado quando o passe falha)",
    "passe comum de bola rolando (só grava escanteio, lateral, falta, tiro de meta...)",
    "técnica comum (só grava enfiada, de trivela...)",
    "parte do corpo não informada (dado ausente de verdade)",
    "nenhum: virou False na limpeza (regra R5)",
    "nenhum: todo passe tem destino",
    "nenhum: todo passe tem origem",
]
nulos
"""),
    md(r"""
**Como o modelo trata:** resultado vazio = certo; tipo e técnica vazios viram a categoria `"nenhum"` (o caso padrão);
os booleanos já chegam como False. Nenhuma linha é descartada por causa de vazio.
"""),
    md(r"""
## 4. Outliers

Primeiro, valores impossíveis nos dados: passe maior que o campo ou fora das linhas.
"""),
    py(r"""
sql('''
SELECT count(*) AS passes,
       round(quantile_cont(pass_length_m, 0.5), 1) AS comprimento_mediano_m,
       round(quantile_cont(pass_length_m, 0.99), 1) AS p99_m,
       round(max(pass_length_m), 1) AS maximo_m,
       count(*) FILTER (WHERE pass_length_m > 125) AS maior_que_diagonal_do_campo,
       count(*) FILTER (WHERE pass_end_location_x_m < 0 OR pass_end_location_x_m > 109.8
                          OR pass_end_location_y_m < 0 OR pass_end_location_y_m > 73.2) AS destino_fora_do_campo
FROM {eventos}
WHERE type_name = 'Pass'
''')
"""),
    md(r"""
Nenhum passe maior que a diagonal do campo (≈ 132 m). Os 1.177 destinos "fora do campo" (0,03% dos passes) são quase todos
passes que **saíram de jogo** (resultado `Out`), registrados até 1 m além da linha. Não é erro: é onde a bola saiu.
Não há valores impossíveis nos dados.

**O outlier que importou foi o do modelo.** Na 1ª versão, em passes raros (curtos, dentro da pequena área), o modelo deu
xA de até **23.579** — impossível, porque xA é uma chance e fica entre 0 e 1. Eram 826 passes acima de 1.
Causa: folhas pequenas na árvore + ligação logarítmica da perda Poisson explodem onde há poucos exemplos.
Correção: folhas com pelo menos 300 passes, regularização e teto de 0,95. Hoje:
"""),
    py(r"""
sql('''
SELECT round(max(xa_modelo), 3) AS maximo,
       round(quantile_cont(xa_modelo, 0.999), 3) AS p99_9,
       round(quantile_cont(xa_modelo, 0.5), 4) AS mediana,
       count(*) FILTER (WHERE xa_modelo > 1) AS acima_de_1
FROM {eventos}
WHERE type_name = 'Pass'
''')
"""),
    md(r"""
**Lição:** olhar o máximo e os percentis altos da **previsão**, não só dos dados. A média escondia o problema.

## 5. Análise exploratória

O alvo (`xa_chute`) é o xG do chute que o passe gerou; 0 se não gerou chute. Quase todo passe vale 0:
"""),
    py(r"""
alvo = sql('''
SELECT round(100 * avg(CASE WHEN xa_chute > 0 THEN 1 ELSE 0 END), 2) AS pct_passes_que_viram_chute,
       round(avg(xa_chute) FILTER (WHERE xa_chute > 0), 3) AS xg_medio_desses_chutes,
       round(sum(xa_chute)) AS soma_xa
FROM {eventos}
WHERE type_name = 'Pass'
''')
alvo
"""),
    md(r"""
Só 1,8% dos passes viram chute. Por isso não dá para medir a criação só com assistências: a maioria dos bons passes
não aparece em número nenhum. O mapa mostra o valor médio do passe **pelo lugar onde ele chega**
(quadrados de 5 m; à esquerda o observado, à direita o do modelo):
"""),
    py(r"""
mapa = sql('''
SELECT floor(pass_end_location_x_m / 5) * 5 AS x, floor(pass_end_location_y_m / 5) * 5 AS y,
       avg(xa_chute) AS observado, avg(xa_modelo) AS modelo, count(*) AS n
FROM {eventos}
WHERE type_name = 'Pass' AND pass_end_location_x_m IS NOT NULL
GROUP BY ALL
HAVING count(*) >= 200
''')
fig, eixos = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
vmax = mapa[["observado", "modelo"]].quantile(0.99).max()
for ax, col, titulo in zip(eixos, ["observado", "modelo"], ["Observado (xG do chute gerado)", "Modelo (xA de todo passe)"]):
    campo(ax)
    grade = mapa.pivot(index="y", columns="x", values=col)
    im = ax.imshow(grade.values, extent=[grade.columns.min(), grade.columns.max() + 5, grade.index.max() + 5, grade.index.min()],
                   cmap="Blues", vmin=0, vmax=vmax, alpha=0.9, zorder=0)
    ax.set_title(titulo)
fig.colorbar(im, ax=eixos, shrink=0.8, label="xA médio do passe que chega ali")
fig.suptitle("Onde o passe vira chance de gol (ataque para a direita)")
salvar_figura(fig, "xa_mapa_destino")
plt.show()
"""),
    md(r"""
Os dois mapas mostram a mesma coisa: o valor do passe só aparece perto da área e explode na faixa central da pequena área.
O do modelo é mais suave porque usa todos os passes, não só os que viraram chute.

## 6. Variáveis do modelo

| Grupo | Variáveis | Por quê |
|---|---|---|
| Onde | origem e destino (x, y), distância ao gol na origem e no destino | o destino é o que mais pesa (mapa acima) |
| Como | comprimento, ângulo, altura, parte do corpo, técnica | cruzamento pelo alto vale diferente de passe rasteiro |
| Situação | tipo (escanteio, falta...), padrão de jogo (contra-ataque...), sob pressão | bola parada e contra-ataque mudam a chance |
| Marcas | cruzamento, recuo (cut-back), inversão, para a área | ações que o analista já reconhece |

**De fora de propósito:** se o passe foi certo e quem chutou. O xA mede a **intenção** do passe; quem finaliza mal não pode tirar valor de quem passou bem.

## 7. Modelo x modelo burro

- Modelo: árvores com gradiente (`HistGradientBoostingRegressor`, perda Poisson, porque o alvo é quase sempre 0 e nunca negativo).
- **Validação sem vazamento:** partidas de número par treinam e as ímpares testam, depois o contrário. Nenhum passe é previsto por um modelo que viu o jogo dele.
- **Modelo burro** (`DummyRegressor`): dá a todo passe a média. Se o modelo não ganhar dele, não serve.
"""),
    py(r"""
v = json.loads((REF / "xa_modelo_validacao.json").read_text(encoding="utf-8"))
pd.DataFrame({
    "medida": ["passes avaliados (fora da amostra)", "erro quadrático do modelo", "erro quadrático do modelo burro",
               "redução do erro", "AUC: separa passe que vira chute (0,5 = acaso)", "soma do xA do modelo", "soma do xG real dos chutes"],
    "valor": [f"{v['passes_avaliados']:,}".replace(",", "."), f"{v['mse_modelo']:.6f}", f"{v['mse_dummy']:.6f}",
              f"{v['ganho_mse_vs_dummy_%']:.1f}%", f"{v['auc_passe_gerou_chute_modelo']:.3f}",
              f"{v['soma_xa_modelo']:,.0f}".replace(",", "."), f"{v['soma_xa_chute']:,.0f}".replace(",", ".")],
})
"""),
    md(r"""
O erro cai 18,5% em relação à média e o modelo separa muito bem os passes que viram chute (0,94).
O ganho no erro parece pequeno porque o alvo é quase sempre zero: mesmo um modelo perfeito na ordenação erra o tamanho de cada chute.

## 8. Calibração

Um modelo pode ordenar bem e errar o tamanho (dizer 0,10 quando o real é 0,05). A conferência: separar os passes em faixas
pela previsão e comparar a média prevista com a média real de cada faixa. Calibrado = pontos na diagonal.
As faixas não têm o mesmo tamanho porque quase todo passe vale perto de zero; por isso os eixos estão em escala logarítmica
(cada marca vale 10 vezes a anterior).
"""),
    py(r"""
cortes = [0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 1]
faixa = "CASE " + " ".join(f"WHEN xa_modelo < {b} THEN '{a:g} a {b:g}'" for a, b in zip(cortes, cortes[1:])) + " END"
cal = sql(f'''
SELECT {faixa} AS faixa_prevista, count(*) AS passes, avg(xa_modelo) AS previsto, avg(xa_chute) AS real
FROM {{eventos}}
WHERE type_name = 'Pass' AND xa_modelo IS NOT NULL
GROUP BY ALL ORDER BY previsto
''')
fig, ax = plt.subplots(figsize=(5.5, 5))
lo, lim = cal.previsto.min() * 0.7, cal[["previsto", "real"]].max().max() * 1.4
ax.plot([lo, lim], [lo, lim], color=CINZA, linewidth=1, linestyle="--", label="calibração perfeita")
ax.plot(cal.previsto, cal.real, color=AZUL, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label="modelo (faixas)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("xA previsto (média do grupo)"); ax.set_ylabel("xA real (média do grupo)")
ax.set_title("Calibração do xA"); ax.legend(frameon=False)
salvar_figura(fig, "xa_calibracao")
plt.show()
cal.round(4)
"""),
    md(r"""
Até 0,05 os pontos ficam em cima da diagonal: quando o modelo diz que um grupo de passes vale 0,03, ele vale 0,03.
Nos passes mais perigosos (acima de 0,1, só 7 mil de 4,1 milhões) o modelo **exagera uns 10%** (diz 0,27, o real é 0,24).
Para ranking de jogadores isso pesa pouco, porque esses passes são raros; é um ponto para melhorar (calibração isotônica no fim).
Somando tudo, a diferença é de 1,2% (7.363 x 7.450).

## 9. Resultado: quem mais cria chance por passe

Premier League 2015/16 (temporada completa na base), só quem jogou 900+ minutos. `xa_modelo_p90` = soma do xA dos passes por 90 minutos.
"""),
    py(r"""
ranking = sql('''
SELECT player_name AS jogador, round(minutos) AS minutos, assistencias,
       round(xa_modelo_p90, 3) AS xa_modelo_p90, round(xa_chute_p90, 3) AS xa_do_chute_p90
FROM {jogador_temporada}
WHERE competition_id = 2 AND season_id = 27 AND minutos >= 900
ORDER BY xa_modelo_p90 DESC
LIMIT 12
''')
ranking
"""),
    md(r"""
De Bruyne e Özil (19 assistências naquela temporada) no topo: o ranking bate com o que se sabe do campeonato.

**As duas medidas concordam?** Por jogador, o xA do modelo e o xA do chute andam juntos, mas não são iguais:
"""),
    py(r"""
jt = sql('''
SELECT player_name, xa_modelo_p90, xa_chute_p90, minutos
FROM {jogador_temporada}
WHERE minutos >= 900
''')
r = jt[["xa_modelo_p90", "xa_chute_p90"]].corr().iloc[0, 1]
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(jt.xa_chute_p90, jt.xa_modelo_p90, s=9, color=AZUL, alpha=0.35, edgecolors="none")
lim = 0.5
ax.plot([0, lim], [0, lim], color=CINZA, linestyle="--", linewidth=1)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("xA do chute por 90 (só passes que viraram chute)"); ax.set_ylabel("xA do modelo por 90 (todo passe)")
ax.set_title(f"{len(jt):,} jogadores com 900+ min | correlação {r:.2f}".replace(",", "."))
salvar_figura(fig, "xa_modelo_x_chute")
plt.show()
"""),
    md(r"""
Correlação de 0,91. Quem fica **abaixo** da diagonal tinha o xA do chute inflado por colegas que finalizaram chances difíceis;
o modelo tira esse efeito e mede só o passe. Exemplo: o Mahrez (Leicester 2015/16) cai do percentil 93 para o 69 entre os pontas.

## 10. Limites

- **Sem a posição dos defensores** no modelo principal: um passe para a área vazia e um para a área lotada valem igual. O 360 da StatsBomb tem isso, mas só para parte dos jogos (ver `scripts/sb_06_espaco_360.py`).
- **Competições incompletas:** na La Liga a base aberta é quase só jogos do Barcelona. Ranking justo só em competição completa (Premier League 2015/16, Copas, Euros).
- **Calibrado na média, não em cada lance:** o xA de um passe isolado é uma estimativa; o valor está na soma de muitos passes.
- **Não substitui o vídeo:** mede a chance criada, não a decisão (havia opção melhor?).
"""),
]


PASSO_02 = [
    md(r"""
# Passo 02 — Relatório ofensivo com mapas de campo

**Pergunta:** como mostrar a um analista, numa página, **onde** e **como** um jogador participa do jogo?
Números por 90 dizem quanto; os mapas dizem onde. Este relatório junta os dois, para um jogador ou para o time, num jogo ou na competição inteira.

Inspirado no relatório mostrado na aula de scouting (Futebol Interativo), refeito com as camadas limpas deste projeto (metros, passe e condução progressivos, xA do Passo 01).

| Painel | O que mostra | Evento da StatsBomb |
|---|---|---|
| Rede de passes | posição média e parcerias dos 11 com mais minutos | `Pass` certo, passador → recebedor |
| Passes | origem → destino; certo, errado, progressivo | `Pass` (sem bola parada) |
| Finalizações | lugar do chute, resultado, xG (tamanho) | `Shot` (pênalti à parte) |
| Dribles | onde tenta e onde acerta | `Dribble` |
| Conduções | carregar a bola 3+ jardas; progressivas em laranja | `Carry` |
| Perdas de posse | desarmado e domínio errado | `Dispossessed`, `Miscontrol` |
| Mapa posicional | % das ações com bola em cada zona | todos os eventos com bola |

**Como usar:** rode a célula do painel, escolha liga e temporada → *Carregar temporada* (cerca de 30 s nas ligas grandes) → jogo (ou todos) → time → jogador (ou o time inteiro) → *Gerar relatório*. Marque *Salvar PNG* para gravar em `relatorios/relatorios_statsbomb/`.

Kernel: **machine_learning** (tem `mplsoccer` e `ipywidgets`).
"""),
    py(r"""
import matplotlib.pyplot as plt
import pandas as pd

from src.relatorio import carregar_eventos, catalogo, painel, relatorio, salvar

cat = catalogo()
print(f"{len(cat)} competições-temporada com eventos | {cat.jogos.sum():,} jogos".replace(",", "."))
cat.groupby(["country_name", "competition_name"], observed=True).agg(temporadas=("season_name", "count"), jogos=("jogos", "sum")) \
   .sort_values("jogos", ascending=False).head(12)
"""),
    md(r"""
## O painel
"""),
    py(r"""
painel()
"""),
    md(r"""
## Exemplo 1: Neymar na Copa do Mundo de 2022

Os mesmos filtros do painel, chamados direto (assim o exemplo fica salvo no notebook).
"""),
    py(r"""
ev = carregar_eventos(43, 106)                          # Copa do Mundo 2022
fig, tab = relatorio(ev, "Brazil", jogador_id=4320.0, titulo_competicao="International | FIFA World Cup 2022")
display(tab.style.format({"por 90": "{:.2f}", "%": "{:.1f}"}, na_rep="").hide(axis="index"))
salvar(fig, "exemplo_neymar_copa_2022")
plt.show()
"""),
    md(r"""
**Leitura:** o Neymar joga pelo **corredor esquerdo, da linha do meio-campo até a entrada da área**: 17% e 14% das ações com bola
nas duas zonas da esquerda entre o meio e a área. Na rede de passes, ele fica entre o Vinícius Júnior e o Lucas Paquetá, a ponte entre a esquerda e o meio.
80% das conduções começam no lado esquerdo, e as progressivas (laranja) levam a bola em direção à área.
Quase todos os dribles (90%) são no campo de ataque, e mais da metade das perdas de posse (53%) acontece no terço final: o preço de quem tenta a jogada difícil.

Os números da tabela respondem "quanto"; os mapas, "onde". Um analista precisa dos dois.

## Exemplo 2: o time inteiro (Brasil na Copa de 2022)

Sem jogador escolhido, o relatório mostra o time. Com milhares de passes, o mapa de passes mostra só os progressivos certos (senão vira uma mancha).
"""),
    py(r"""
fig, _ = relatorio(ev, "Brazil", paineis=["Rede de passes", "Passes", "Mapa posicional"],
                   titulo_competicao="International | FIFA World Cup 2022")
salvar(fig, "exemplo_brasil_copa_2022")
plt.show()
"""),
    md(r"""
## Por que os mapas só existem aqui (e não com a API-Football ou o ogol)

Os mapas precisam de **dados de evento**: cada ação com o lugar (x, y), o jogador e, no passe, quem recebeu. A StatsBomb tem isso.
A API-Football e o ogol trazem **totais por jogo** (passes, chutes, dribles, gols, minutos) e a escalação. Cruzar as duas fontes não cria coordenada:

| Painel | Com API-Football + ogol | Por quê |
|---|---|---|
| Passes, finalizações, dribles, conduções, perdas | **não** | não há x, y de nenhuma ação |
| Rede de passes | **não** | não há quem passou para quem; só quem deu a assistência do gol (rede de assistências, muito rala) |
| Mapa posicional | **aproximado** | a escalação traz a casa do jogador na formação (linha, coluna). Dá o mapa "onde ele é escalado", não "onde ele joga" |
| Números por 90, radar, percentis, simulação | **sim** | é o que os totais por jogo permitem (Passos 08 a 13 do projeto Contratacoes_Cruzeiro; o Passo 13 é o relatório sem coordenadas) |
| Gols por minuto e por placar | **sim, também na Copinha** | a súmula da API tem o minuto de cada gol; na Copinha, o texto da escalação do ogol também traz o minuto do gol, da entrada e da saída (2017-2026) |

Fazer um mapa de passes "estimado" a partir do total de passes seria inventar dado. Por isso os mapas ficam só onde existe evento.

## Limites

- **Competições incompletas:** a base aberta não tem todas as partidas de várias ligas (na La Liga, quase só jogos do Barcelona). O recorte "todos os jogos" é o que existe na base.
- **A rede de passes usa os 11 com mais minutos** no recorte; num torneio com rodízio, um titular de poucos jogos pode ficar de fora.
- **Posição média não é formação:** a rede mostra onde cada um passa e recebe em média; um jogador que alterna lados aparece no meio.
- **Só ações com bola:** pressão, cobertura e posicionamento sem bola não estão nos mapas (ver o espaço 360 em `scripts/sb_06_espaco_360.py`).

Dados: StatsBomb Open Data.
"""),
]


PASSO_03 = [
    md(r"""
# Passo 03 — Ações defensivas que deram certo, z-score e pizza (aula de 21/12)

**Pergunta:** os scripts em R da aula de 21/12 (StatsBombR) acrescentam o quê a este projeto?

A maior parte já existia nas camadas limpas. Entram duas coisas novas: **o sucesso das ações defensivas** e o **z-score com o gráfico de pizza**.

| Item da aula (arquivo R) | Já existia aqui? | O que foi feito |
|---|---|---|
| Baixar os dados (`import_data_statsbomb*.R`, StatsBombR) | sim | `git clone` do open-data + `sb_02_limpar.py` |
| Jardas para metros (`cleaning_data.R`) | sim | `sb_02_limpar.py` (com prova no Passo 01) |
| Placar no momento do lance e resultado final (`calculate_match_state`) | sim | `placar_time`, `placar_adv`, `game_state` em `sb_03_consumo.py` |
| Ação que entra na área (`to_box`) | sim | `para_area` e `entrada_area` em `sb_03_consumo.py` |
| xA = xG do próximo chute da posse (`add_xA`) | sim, e com modelo | `xa_chute` (o da aula) e `xa_modelo` (Passo 01) |
| **Sucesso das ações defensivas** (`tag_defensive_actions`) | **não** | **`scripts/sb_07_defesa.py`** |
| **Z-score** (`z_score.R`) | **não** (o comparador usa percentil) | **`src/zscore.py`**, por posição |
| **Pizza do jogador** (`viz.R`) | **não** | **`src/zscore.py`**, mesma escala da aula |
| Tabelas `gt` (`viz.R`) | equivalente | tabelas do Passo 02 (pandas) |

Dados: StatsBomb Open Data. O JSON original não é republicado.
"""),
    py(INICIO + r"""
from src import zscore as zs
from src.config import CONSUMO
"""),
    md(r"""
## 1. Como cada ação defensiva é marcada

Regras da aula, na mesma ordem (a primeira que bate decide):

| Ação | Certa | Errada | Outra (sem desfecho claro) |
|---|---|---|---|
| Duelo (desarme) e interceptação | Won, Success | Lost | |
| Goleiro | Success, Saved, Claim, Safe | qualquer outro desfecho | Danger |
| Recuperação de bola | sem falha (**diferença 1**) | com falha | |
| Bloqueio e corte | a próxima ação é do mesmo time (recuperação, falta sofrida ou passe) | a próxima é do adversário, ou a bola saiu | o resto |
| Foi driblado | | sempre | |
| Proteção de bola (Shield) | sempre | | |

**Diferença 1:** na aula, a recuperação de bola sem falha ficava sem marcação (só as falhas contavam). Aqui ela conta como certa.
**Diferença 2:** a "próxima ação" do bloqueio ou corte é procurada dentro da mesma partida. Na aula, a última ação de um jogo podia olhar para a primeira do jogo seguinte.

A conta completa está em `scripts/sb_07_defesa.py`; o resumo de todas as 81 competições-temporada fica em `referencias/log_defesa.txt`.
"""),
    py(r"""
print((REF / "log_defesa.txt").read_text(encoding="utf-8"))
"""),
    md(r"""
**Conferência:** cada tipo de ação só tem os desfechos que a regra permite (foi driblado só errada, proteção só certa, recuperação nunca "outra").

**O que chama atenção:** só **24% dos cortes** (Clearance) contam como certos. O corte típico manda a bola para longe, e quem pega a sobra muitas vezes é o adversário.
Pela regra da aula, isso é erro. É uma escolha de definição, não um fato: o corte que tira a bola da área cumpriu o papel, mesmo que o adversário recupere no meio-campo.
O efeito aparece no próximo item.
"""),
    md(r"""
## 2. Quem mais acerta: Premier League 2015/16

Temporada completa na base aberta (380 jogos). Volantes e zagueiros com 900+ minutos e pelo menos 100 ações defensivas com desfecho.
`def_pct` = ações certas ÷ (certas + erradas); `def_total_p90` = quantas ações defensivas com desfecho a cada 90 minutos.
"""),
    py(r"""
t = zs.tabela(2, 27)                                       # Premier League 2015/16
d = t[t.grupo.isin(["Volante", "Zagueiro"]) & (t.minutos >= 900) & (t.def_total >= 100)].copy()
d["def_pct_sem_cortes"] = 100 * (d.def_certas - d.def_bloqueio_corte_certas) / (d.def_total - d.def_bloqueio_corte_total)
cols = ["nome", "grupo", "minutos", "def_total", "def_total_p90", "def_pct", "def_pct_sem_cortes"]
fmt = {"minutos": "{:.0f}", "def_total": "{:.0f}", "def_total_p90": "{:.1f}", "def_pct": "{:.0f}%", "def_pct_sem_cortes": "{:.0f}%"}
print("Os 8 que mais acertam")
display(d.sort_values("def_pct", ascending=False)[cols].head(8).style.format(fmt).hide(axis="index"))
print("Os 5 que menos acertam")
display(d.sort_values("def_pct")[cols].head(5).style.format(fmt).hide(axis="index"))
print("Mediana de def_pct por grupo:", d.groupby("grupo").def_pct.median().round(0).to_dict())
"""),
    md(r"""
**Leitura:** os volantes dominam o topo; os zagueiros, o fundo. Entre os que menos acertam está o **Robert Huth, zagueiro do Leicester campeão** daquela temporada.
A coluna `def_pct_sem_cortes` mostra por quê: tirando bloqueios e cortes, a taxa dele sobe muito. Zagueiro de time que defende baixo corta muita bola, e a regra conta a sobra perdida como erro dele.

Conclusão para o uso: `def_pct` **só compara jogadores da mesma posição**, e o analista precisa saber que o corte pesa contra quem defende perto da própria área.
"""),
    md(r"""
## 3. Z-score: a distância até a média, e não só a ordem

**Z-score** = (valor do jogador − média do grupo) ÷ desvio-padrão do grupo. Zero é a média; +1 é um desvio-padrão acima; +3 é raríssimo.
O **percentil** diz só a ordem (quantos estão abaixo). O z-score diz **quão longe** ele está.

**Diferença em relação à aula:** lá o z-score é calculado sobre todos os jogadores juntos. Aqui, dentro do mesmo grupo de posição e da mesma temporada, só com 900+ minutos.
Sem isso, a interceptação de um zagueiro seria comparada com a de um ponta, e todo zagueiro pareceria um craque defensivo.

Exemplo com os centroavantes: o percentil dá 100 ao Agüero e 97 ao Sturridge, quase empatados. O z-score mostra que o Agüero está muito mais longe do resto.
"""),
    py(r"""
cols_z = ["interceptacoes_p90", "recuperacoes_p90", "pressoes_p90", "def_duelo_certas_p90", "def_pct", "def_driblado_total_p90",
          "passes_certos_p90", "passes_progressivos_certos_p90", "conducoes_progressivas_p90", "duelos_aereos_ganhos_p90",
          "xa_modelo_p90", "gols_p90"]
z = zs.zscore(t, cols_z)
ca = z[z.grupo == "Centroavante"].sort_values("gols_p90", ascending=False)[["nome", "minutos", "gols_p90", "gols_p90_z", "gols_p90_pct"]]
display(ca.head(5).style.format({"minutos": "{:.0f}", "gols_p90": "{:.2f}", "gols_p90_z": "{:+.2f}", "gols_p90_pct": "{:.0f}"}).hide(axis="index"))
print(f"{len(ca)} centroavantes com 900+ minutos")
"""),
    md(r"""
**Quando o z-score engana:** em métricas muito assimétricas (gols, assistências), quase todos ficam perto de zero e poucos disparam.
O desvio-padrão fica pequeno e qualquer valor alto vira um z enorme. Por isso a pizza corta em ±3, como na aula, e o percentil continua sendo a leitura principal do comparador (`sb_05_comparar.py`).
Os dois juntos respondem perguntas diferentes: **o percentil diz em que posição ele está; o z-score diz se a diferença é grande ou pequena.**

## 4. A pizza do jogador

Mesma escala da aula: o centro é −3, o círculo tracejado é a média do grupo e a borda é +3. Azul = acima da média; cinza = abaixo.
Exemplo: **N'Golo Kanté**, Leicester 2015/16, comparado com os outros meias da temporada.
"""),
    py(r"""
nomes = {"interceptacoes_p90": "Interceptações", "recuperacoes_p90": "Recuperações", "pressoes_p90": "Pressões",
         "def_duelo_certas_p90": "Desarmes certos", "def_pct": "% de ações\ndefensivas certas", "def_driblado_total_p90": "Driblado\n(menos é melhor)",
         "passes_certos_p90": "Passes certos", "passes_progressivos_certos_p90": "Passes\nprogressivos", "conducoes_progressivas_p90": "Conduções\nprogressivas",
         "duelos_aereos_ganhos_p90": "Duelos aéreos\nganhos", "xa_modelo_p90": "xA", "gols_p90": "Gols"}
k = z[z.nome.str.contains("Kant")].iloc[0]
n = int((z.grupo == k.grupo).sum())
fig = zs.pizza(k, cols_z, nomes, f"{k.nome} | Premier League 2015/16",
               f"Comparado com os {n} {k.grupo.lower()}s da temporada com 900+ minutos ({k.minutos:.0f} min). Valores por 90 minutos.")
salvar_figura(fig, "pizza_kante_2015")
plt.show()
"""),
    md(r"""
**Leitura:** o Kanté está **3,7 desvios-padrão acima** dos meias em interceptações e mais de 2 acima em recuperações e desarmes certos: o perfil do volante que rouba bola.
Com a bola, fica perto da média ou abaixo (passes, xA, gols). A taxa de acerto defensivo fica na média: ele não acerta mais do que os outros, ele **tenta e ganha muito mais vezes**.
É a diferença entre volume (`_p90`) e eficiência (`def_pct`), e a pizza mostra as duas na mesma figura.

## 5. Limites

- **A regra do corte pesa contra zagueiros de time que defende baixo** (item 2). Para zagueiros, olhar também `def_pct_sem_cortes`.
- **O z-score depende do grupo:** com poucos jogadores (goleiros, torneios curtos) a média e o desvio mudam muito com um nome a mais ou a menos.
- **Competições incompletas** (La Liga = quase só Barcelona) não servem para z-score: o grupo não representa a liga.
- **Não substitui o vídeo:** a marcação diz se a ação deu certo, não se era a ação certa a tomar.

Dados: StatsBomb Open Data.
"""),
]


PASSO_04 = [
    md(r"""
# Passo 04 — Como joga a campeã: Argentina na Copa do Mundo 2022 (aulas de 21/12)

**Pergunta:** qual foi o modelo de jogo da Argentina campeã, fase por fase, e quem fez o time andar?

A Argentina é comparada com as **32 seleções da Copa** (médias por jogo, salvo %). A frase "o 3º maior entre 32 seleções" quer dizer: só 2 seleções tiveram número maior.
Os gráficos usam as cores da Argentina: **celeste** e **dourado** (o sol da bandeira).

| Parte | O que responde |
|---|---|
| 1. Zona 1: construção (terço defensivo) | tempo em cada terço, tiro de meta (para onde e se manteve a posse), passes curtos x longos, passe progressivo de 15 m |
| 2. Zona 2: progressão (terço médio) | posses que chegaram ao último terço x voltaram ao início, chances criadas |
| 3. Pressão, pós-perda e transições | PPDA, pressão nos 5 s depois de perder, o que o adversário fez depois de roubar, o que a Argentina fez depois de roubar |
| 4. Organização defensiva | até onde o adversário chegou, altura e comprimento do bloco (fotos 360), finalizações e cruzamentos sofridos |
| 5. Bola parada | escanteios convertidos e defendidos, finalizações de bola parada a favor e contra |
| 6. Pitch control (fotos 360) | que espaço a Argentina dominou para avançar e onde deu espaço |
| 7. Ritmo dos jogadores | quem está acima ou abaixo da média do próprio time |
| 8. Individual: top 20 da Copa | passes, finalizações, gols, conduções, perdas, ações para a área, dribles, xG, xA |

Dados: StatsBomb Open Data (eventos e 360 da Copa 2022, 64 jogos). O JSON original não é republicado.
"""),
    py(r"""
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src import modelo_jogo as mj
from src import pitch_control as pc
from src import zscore
from src.config import CONSUMO
from src.graficos import salvar_figura
from src.relatorio import carregar_minutos

COMP, TEMP, TIME = 43, 106, "Argentina"
e = mj.carregar(COMP, TEMP)
t = mj.tabela_times(e).join(mj.transicoes(e).drop(columns=[], errors="ignore"), rsuffix="_tr")
d360 = pd.read_parquet(CONSUMO / "espaco_360" / "time_partida_360.parquet").query("competition_id == @COMP and season_id == @TEMP")
t = t.join(d360.groupby("defensor")[["linha_altura_m", "bloco_comprimento_m", "linha_largura_m", "pct_costas_certos"]].mean())
print(f"{e.match_id.nunique()} jogos, {t.shape[0]} seleções, {len(e):,} eventos. Argentina: {int(t.loc[TIME, 'jogos'])} jogos.".replace(",", "."))


def painel(linhas):
    # Argentina x média da Copa x posição entre as 32
    out = []
    for rot, col, casas in linhas:
        v = t.loc[TIME, col]
        out.append({"Métrica": rot, "Argentina": f"{v:.{casas}f}".replace(".", ","),
                    "Média da Copa": f"{t[col].mean():.{casas}f}".replace(".", ","), "Posição": mj.posicao(v, t[col])})
    return pd.DataFrame(out).set_index("Métrica")
"""),
    md(r"""
## 1. Zona 1 — construção (terço defensivo)

**Definições.** Terços de 36,6 m. *Tempo em cada terço*: soma do tempo entre um evento e o próximo da mesma posse (no máximo 15 s por intervalo), pelo terço onde a bola estava.
*Passe longo*: 32 m ou mais. *Progressivo de 15 m*: passe de bola rolando que deixa a bola 15 m mais perto do gol adversário.
*Posse mantida no tiro de meta*: a mesma posse teve mais alguma ação com bola da Argentina depois da cobrança.
*Field tilt*: das ações com bola no último terço do campo, que % foi da Argentina nos jogos dela.
"""),
    py(r"""
display(painel([
    ("Minutos com a bola por jogo", "min_posse", 1),
    ("Minutos com a bola no terço defensivo", "min_defensivo", 1),
    ("Minutos com a bola no terço médio", "min_médio", 1),
    ("Minutos com a bola no último terço", "min_último", 1),
    ("% do tempo de posse no terço médio", "pct_médio", 1),
    ("Field tilt (%)", "field_tilt", 1),
    ("Passes curtos por jogo saindo do 1º terço", "constr_passes_curtos_pj", 1),
    ("  % certos", "constr_passes_curtos_certos_pct", 1),
    ("  % que levaram a jogada ao meio", "constr_passes_curtos_levou_meio_pct", 1),
    ("Passes longos por jogo saindo do 1º terço", "constr_passes_longos_pj", 1),
    ("  % certos", "constr_passes_longos_certos_pct", 1),
    ("  % que levaram a jogada ao meio", "constr_passes_longos_levou_meio_pct", 1),
    ("Passes progressivos de 15 m por jogo", "prog15_pj", 1),
    ("  % certos", "prog15_certos_pct", 1),
    ("Tiros de meta por jogo", "tiros_meta_pj", 1),
    ("  % longos (32 m+)", "tiros_meta_longos_pct", 1),
    ("  % com posse mantida", "tiros_meta_posse_mantida_pct", 1),
    ("  tiro de meta longo: % com posse mantida", "tiro_meta_longo_mantida_pct", 1),
]))
"""),
    py(r"""
fig, ax = plt.subplots(figsize=(6.5, 9.5))
mj.grafico_tiros_de_meta(e, TIME, ax)
salvar_figura(fig, "arg_tiros_de_meta")
plt.show()
"""),
    md(r"""
**Leitura da Zona 1.** A Argentina **constrói curto e com paciência**. Fica 36,5 min por jogo com a bola (2º maior entre 32) e quase metade desse tempo (47,6%) no terço médio.
Saindo do 1º terço, são 117 passes curtos por jogo (9º maior) e só 17 longos (6º menor). Acerto e efetividade desses passes ficam na média: o que diferencia é o **volume de passe curto**, não a precisão.
Passes progressivos de 15 m: 67,6 por jogo (8º menor). Ela progride menos com o passe vertical e mais trocando passes curtos.
**Tiro de meta:** poucos (5,6 por jogo, 6º menor, porque sofreu poucas finalizações), 56% longos e 79% com posse mantida (10º menor). No gráfico: os curtos (dentro e perto da área) foram todos mantidos; os longos foram sobretudo para o **lado esquerdo do meio-campo** (10 dos 39), onde a posse foi mantida em 6.
"""),
    md(r"""
## 2. Zona 2 — progressão (terço médio)

Cada posse que passou pelo terço médio (e não começou no último terço) ganha um rótulo:
**chegou ao último terço direto**, **voltou ao 1º terço e depois chegou**, **voltou ao 1º terço e não chegou**, ou **parou no terço médio** (perdeu a bola ou a jogada parou ali).
*Chance criada*: passe que gerou finalização. *Grande chance*: finalização com xG de 0,20 ou mais.
"""),
    py(r"""
cats = ["chegou ao último terço direto", "voltou ao 1º terço e depois chegou", "voltou ao 1º terço e não chegou", "parou no terço médio"]
cores = [mj.CELESTE_ESCURO, mj.CELESTE, mj.DOURADO, mj.CINZA]
media = t[[f"prog_{c}" for c in cats]].mean()
fig, ax = plt.subplots(figsize=(11, 2.6))
mj.barra_comparada(ax, {f"{TIME} ({t.loc[TIME, 'posses_meio_pj']:.0f} posses por jogo)": t.loc[TIME, [f"prog_{c}" for c in cats]].rename(lambda c: c[5:]),
                        f"Média das 32 seleções ({t.posses_meio_pj.mean():.0f} por jogo)": media.rename(lambda c: c[5:])},
                   cats, cores, "O que aconteceu com as posses que passaram pelo terço médio (% das posses)")
salvar_figura(fig, "arg_progressao_terco_medio")
plt.show()
display(painel([
    ("Posses por jogo que passaram pelo terço médio", "posses_meio_pj", 1),
    ("% que chegaram ao último terço direto", "prog_chegou ao último terço direto", 1),
    ("% que voltaram ao 1º terço e depois chegaram", "prog_voltou ao 1º terço e depois chegou", 1),
    ("% que voltaram ao 1º terço e não chegaram", "prog_voltou ao 1º terço e não chegou", 1),
    ("Finalizações por jogo", "chutes_pj", 1),
    ("xG por jogo", "xg_pj", 2),
    ("xG por finalização", "xg_por_chute", 2),
    ("Chances criadas (passes para finalização) por jogo", "chances_criadas_pj", 1),
    ("Grandes chances (xG 0,20+) por jogo", "grandes_chances_pj", 1),
    ("Gols (sem disputa de pênaltis)", "gols", 0),
]))
s = mj.chutes(e)
fig, ax = plt.subplots(figsize=(7.5, 7))
mj.grafico_chutes(ax, s[s.team_name == TIME], f"Finalizações da {TIME} na Copa")
salvar_figura(fig, "arg_finalizacoes")
plt.show()
"""),
    md(r"""
**Leitura da Zona 2.** Das 64 posses por jogo que passaram pelo terço médio (6º maior), só 36% chegaram ao último terço direto (8º menor). Em 19% a bola **voltou ao 1º terço e depois chegou**, e em 19% voltou e não chegou (4º maior).
É o retrato de um time que **recua a bola para recomeçar em vez de forçar a jogada**.
Mesmo assim, foi dos que mais criaram: 14,4 finalizações por jogo (4º maior), 1,99 xG por jogo (3º maior), 0,14 xG por finalização (4º maior: chuta de lugares melhores) e 2,7 grandes chances por jogo (4º maior). Foram 15 gols, o 2º maior número da Copa.
"""),
    md(r"""
## 3. Pressão, pós-perda e transições

**Definições.**
- *PPDA*: passes do adversário (bola rolando) nos 60% do campo dele ÷ ações defensivas da Argentina nessa zona (desarme, interceptação, falta, foi driblado). **Menor = pressiona mais.**
- *Perda em jogo aberto*: o adversário começa uma posse de bola rolando ou contra-ataque logo depois de uma posse da Argentina (não conta lateral, tiro de meta, falta).
- *Pressão pós-perda*: depois da perda, algum jogador da Argentina pressionou o portador nos primeiros 5 s.
- *Transição defensiva*: depois de roubar, o adversário chegou ao último terço em até 10 s / finalizou em até 15 s.
- *Transição ofensiva*: o mesmo, com a Argentina roubando.

Detalhe da StatsBomb: se o time perde e recupera em poucos segundos sem o adversário dominar a bola, **a posse não muda**. Por isso "recuperou em 10 s" fica baixo para todos: a maior parte das recuperações rápidas nem aparece como perda.
"""),
    py(r"""
display(painel([
    ("PPDA (menor = pressiona mais)", "ppda", 1),
    ("Pressões por jogo", "pressoes_pj", 0),
    ("Contrapressões por jogo (pressão logo após perder)", "contrapressao_pj", 1),
    ("% das pressões no último terço", "pressoes_ultimo_terco_pct", 1),
    ("Altura média das ações defensivas (m do próprio gol)", "altura_defesa_m", 1),
    ("Perdas em jogo aberto por jogo", "perdas_aberto_pj", 1),
    ("% das perdas com pressão no portador em 5 s", "pos_perda_pressao_5s_pct", 1),
    ("% das perdas recuperadas em até 10 s", "pos_perda_recupera_10s_pct", 1),
    ("Transição defensiva: adversário no último terço em 10 s (%)", "trans_def_adv_ultimo_10s_pct", 1),
    ("Transição defensiva: adversário finalizou em 15 s (%)", "trans_def_adv_chute_15s_pct", 1),
    ("Roubadas em jogo aberto por jogo", "roubadas_aberto_pj", 1),
    ("Transição ofensiva: chegou ao último terço em 10 s (%)", "trans_of_ultimo_10s_pct", 1),
    ("Transição ofensiva: finalizou em 15 s (%)", "trans_of_chute_15s_pct", 1),
    ("Transição ofensiva: metros avançados em 10 s", "trans_of_metros_10s", 1),
    ("Posses que começam com recuperação: % que viraram finalização", "recup_virou_chute_pct", 1),
    ("xG por jogo nascido de recuperação", "recup_xg_pj", 2),
]))
fig, ax = plt.subplots(1, 2, figsize=(13, 9.5))
mj.grafico_pressao(ax[0], e, TIME)
mj.grafico_acoes_defensivas(ax[1], e, TIME)
salvar_figura(fig, "arg_pressao_recuperacao")
plt.show()
"""),
    md(r"""
**Leitura.** A Argentina **não é um time de pressão alta**: o PPDA de 12,3 fica no meio da tabela (13º menor) e só 22,6% das pressões acontecem no último terço (15º menor).
O forte é **o que ela faz logo depois de perder a bola**:
- perde pouco a bola em jogo aberto: 26 vezes por jogo (2º menor);
- contrapressiona muito: 30,6 contrapressões por jogo (3º maior); pressiona o portador nos 5 s seguintes em 49% das perdas (6º maior);
- o adversário finalizou em até 15 s em só 1,1% das perdas (3º menor).

**Transição ofensiva: eficiente, não volumosa.** Rouba na média (31 por jogo) e avança em 10 s o mesmo que a média (19 m), mas finaliza em até 15 s em 6,9% das roubadas (6º maior). E 16,7% das posses que começam com recuperação viram finalização (2º maior).
"""),
    md(r"""
## 4. Organização defensiva

*Até onde o adversário chegou*: % das posses do adversário (sem contar saída de bola) que chegaram ao terço médio, ao último terço e que terminaram em finalização.
*Bloco (fotos 360)*: em cada passe do adversário, a StatsBomb mostra onde estavam os defensores. **Altura da linha** = distância média do último defensor ao próprio gol; **comprimento do bloco** = do último ao primeiro defensor de linha; **% certos nas costas** = passes do adversário para trás da linha de defesa que chegaram (menor = defende melhor a profundidade).
"""),
    py(r"""
display(painel([
    ("Posses do adversário por jogo", "org_adv_posses_pj", 1),
    ("% que chegaram ao terço médio", "org_adv_chegou_meio_pct", 1),
    ("% que chegaram ao último terço", "org_adv_chegou_ultimo_pct", 1),
    ("% que terminaram em finalização", "org_adv_chute_pct", 1),
    ("Finalizações sofridas por jogo", "chutes_contra_pj", 1),
    ("xG sofrido por jogo", "xg_contra_pj", 2),
    ("Cruzamentos sofridos por jogo (bola rolando)", "cruzamentos_contra_pj", 1),
    ("  % certos", "cruzamentos_contra_certos_pct", 1),
    ("Altura da linha de defesa (m do próprio gol, 360)", "linha_altura_m", 1),
    ("Comprimento do bloco (m, 360)", "bloco_comprimento_m", 1),
    ("Largura da linha de defesa (m, 360)", "linha_largura_m", 1),
    ("% dos passes nas costas da defesa que chegaram (360)", "pct_costas_certos", 1),
]))
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
mj.grafico_chutes(ax[0], s[s.adversario == TIME], f"Finalizações dos adversários contra a {TIME}")
mj.grafico_cruzamentos(ax[1], e, TIME)
salvar_figura(fig, "arg_defesa_chutes_cruzamentos")
plt.show()
"""),
    md(r"""
**Leitura.** Os adversários chegaram ao último terço em 56% das posses (10º menor) e só 7,6% terminaram em finalização (4º menor). Resultado: 6,4 finalizações e 0,61 xG sofridos por jogo, os **2º menores da Copa**.
**Bloco (360):** a linha de defesa fica na altura média (38 m do próprio gol, 13º maior), mas o bloco é mais comprido que a média (25,6 m, 3º maior). Existe espaço entre as linhas.
Mesmo assim, **a profundidade foi muito bem defendida**: só 42,5% dos passes nas costas da defesa chegaram (2º menor).
Cruzamentos: poucos (6,7 por jogo, 5º menor) e só 28% chegaram a um companheiro. No mapa de finalizações sofridas, a maioria é vermelha (errada ou bloqueada); foram 5 gols sem pênalti.
"""),
    md(r"""
## 5. Bola parada (ataque e defesa)

*Escanteio convertido*: alguma finalização da posse do escanteio virou gol. *Escanteio defendido*: escanteio do adversário que não virou gol.
*Finalização de bola parada*: a jogada nasceu de escanteio, falta ou lateral (pênaltis fora).
"""),
    py(r"""
display(painel([
    ("Escanteios a favor por jogo", "escanteios_pj", 1),
    ("  % que geraram finalização", "escanteios_chute_pct", 1),
    ("  % convertidos em gol", "escanteios_gol_pct", 1),
    ("Escanteios contra por jogo", "escanteios_contra_pj", 1),
    ("  % sem finalização do adversário", "escanteios_contra_sem_chute_pct", 1),
    ("  % defendidos (sem gol)", "escanteios_defendidos_pct", 1),
    ("Finalizações de bola parada a favor por jogo", "bp_chutes_favor_pj", 1),
    ("xG de bola parada a favor por jogo", "bp_xg_favor_pj", 2),
    ("Gols de bola parada a favor", "bp_gols_favor", 0),
    ("Finalizações de bola parada contra por jogo", "bp_chutes_contra_pj", 1),
    ("xG de bola parada contra por jogo", "bp_xg_contra_pj", 2),
    ("Gols de bola parada contra", "bp_gols_contra", 0),
]))
bp = s[s.origem.isin(["escanteio", "falta", "lateral"])]
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
mj.grafico_chutes(ax[0], bp[bp.team_name == TIME], f"Bola parada: finalizações da {TIME}")
mj.grafico_chutes(ax[1], bp[bp.adversario == TIME], f"Bola parada: finalizações contra a {TIME}")
salvar_figura(fig, "arg_bola_parada")
plt.show()
"""),
    md(r"""
**Leitura.** **Ataque:** bola parada produtiva. Foram 0,70 xG de bola parada por jogo (6º maior) e 5 gols em jogadas nascidas de escanteio, falta ou lateral (2º maior).
**Defesa:** a Argentina sofreu poucos escanteios (2,7 por jogo, 4º menor) e nenhum virou gol. Mas sofreu 4 gols em jogadas de bola parada (2º maior), com xG contra baixo (0,31 por jogo, 5º menor).
Ou seja, **cedeu poucas chances de bola parada, mas as que cedeu viraram gol**. Com 7 jogos, isso pesa muito.
"""),
    md(r"""
## 6. Pitch control: que espaço a Argentina dominou e onde deu espaço

**O que é.** Para cada ponto do campo, a chance de o time com a bola chegar primeiro nele. Feito com as **fotos 360** de cada passe de bola rolando (49 mil passes da Copa com foto).

**O que os dados abertos permitem e o que não permitem.** A foto 360 mostra **onde** estava cada jogador visível no instante do passe, mas **não traz velocidade, direção da corrida nem quem é cada jogador** (só o passador é identificado).
Por isso o modelo aqui considera todos parados: tempo até o ponto = 0,7 s de reação + distância ÷ 5 m/s, e o controle vem da diferença entre o mais rápido de cada lado (forma do modelo de Spearman, 2018).
Responder "qual jogador domina a área pela velocidade e direção da corrida" exige **dados de rastreamento** (25 fotos por segundo, com identificação), que não são abertos.
O que dá para responder por jogador: **quem recebe a bola em espaço dominado** (o recebedor está no evento do passe).

Só conta a parte do campo que a câmera via em cada foto. Ataque sempre para cima.
"""),
    py(r"""
ctrl, ev360 = pc.resumo(COMP, TEMP, TIME)
fig, ax = plt.subplots(1, 3, figsize=(18, 9.5))
pc.mapa(ax[0], ctrl["time"], ctrl["cont_time"], f"{TIME} com a bola:\nchance de chegar primeiro em cada ponto")
im = pc.mapa(ax[1], ctrl["time"] - ctrl["media"], ctrl["cont_time"], f"Espaço que a {TIME} gerou:\nArgentina menos a média da Copa", diferenca=True)
pc.mapa(ax[2], ctrl["adversarios"] - ctrl["media"], ctrl["cont_adversarios"], f"Espaço que a {TIME} deu:\nadversários dela menos a média da Copa", diferenca=True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color="#2B6CB0", label="celeste: o time com a bola controla mais (1º mapa) / mais que a média (2º e 3º)"),
                    Patch(color="#e8710a", label="laranja: controla menos que a média"),
                    Patch(color="#9aa0a6", label="cinza (1º mapa): a defesa chega primeiro")],
           loc="lower center", ncol=1, frameon=False, fontsize=10)
fig.subplots_adjust(bottom=0.13)
salvar_figura(fig, "arg_pitch_control")
plt.show()

arg = ev360[ev360.team_name == TIME].copy()
arg["terco_destino"] = pd.cut(arg.pass_end_location_x_m, [-1, mj.T1, mj.T2, 200], labels=["defensivo", "médio", "último"])
ref = ev360[ev360.team_name != TIME].assign(terco_destino=lambda d: pd.cut(d.pass_end_location_x_m, [-1, mj.T1, mj.T2, 200], labels=["defensivo", "médio", "último"]))
media_terco = ref.groupby("terco_destino", observed=True).controle_destino.mean()
apel = e.drop_duplicates("player_id").set_index("player_name").jogador_apelido
rec = (arg[arg.terco_destino.isin(["médio", "último"])]
       .groupby(["pass_recipient_name", "terco_destino"], observed=True).controle_destino.agg(["size", "mean"]).reset_index())
rec = rec[rec["size"] >= 25]
rec["acima_da_media_copa"] = rec["mean"] - rec.terco_destino.map(media_terco).astype(float)
rec["Jogador"] = [apel.get(n) if isinstance(apel.get(n), str) else n for n in rec.pass_recipient_name]
tab = rec.rename(columns={"terco_destino": "Terço onde recebeu", "size": "Passes recebidos", "mean": "Controle médio onde recebeu"})
tab = tab.sort_values(["Terço onde recebeu", "acima_da_media_copa"], ascending=[False, False])
print("Média da Copa (outras seleções) do controle onde a bola chega:", media_terco.round(2).to_dict())
display(tab[["Jogador", "Terço onde recebeu", "Passes recebidos", "Controle médio onde recebeu", "acima_da_media_copa"]]
        .rename(columns={"acima_da_media_copa": "Diferença para a média da Copa no terço"}).round(2).set_index("Jogador"))
"""),
    md(r"""
**Leitura.** **1º mapa.** Com a bola, a Argentina chega primeiro no próprio campo e nos corredores. Perto da área adversária, quem chega primeiro é a defesa (cinza).
**2º mapa (espaço que gerou).** Teve **mais espaço que a média** no próprio campo, sobretudo no **lado esquerdo da construção** (celeste forte), e nos corredores.
Teve **menos espaço** no meio do campo de ataque e na entrada da área (laranja), porque os adversários se fecharam contra ela.
**3º mapa (espaço que deu).** Os adversários atacam para cima. Eles tiveram **mais espaço que a média na própria saída de bola**, principalmente do lado direito deles (celeste embaixo): a Argentina deixava o rival construir atrás.
No campo da Argentina (parte de cima), tiveram **menos espaço que a média** (laranja), principalmente pelos lados.

**Quem recebe em espaço dominado (tabela).** No último terço, a média da Copa é 0,59. Enzo Fernández (0,85), Di María (0,79) e Acuña (0,78) receberam bem acima disso.
Messi (0,62) fica perto da média. Julián Álvarez (0,47) e Lautaro (0,43) ficam abaixo: recebem marcados, entre os zagueiros. É a função do centroavante, não necessariamente uma falha.
"""),
    md(r"""
## 7. Ritmo dos jogadores: quem está acima da média do próprio time

**Ritmo** aqui tem quatro medidas, todas por 90 minutos: ações com bola (participação), passes, pressões (ritmo sem bola) e **tempo com a bola** (do domínio até o passe, chute ou perda; menos tempo = joga mais rápido).
A comparação é com a **média da Argentina** (ponderada pelos minutos), não com a Copa. Goleiro fora. Mínimo de 270 minutos.
"""),
    py(r"""
r = mj.ritmo(e, carregar_minutos(COMP, TEMP), TIME)
fig, med = mj.grafico_ritmo(r, TIME)
salvar_figura(fig, "arg_ritmo_jogadores")
plt.show()
"""),
    md(r"""
**Leitura.** - **De Paul é o motor do time:** 227 ações com bola e 80 passes por 90, os maiores da Argentina, e ainda 15,7 pressões. Enzo Fernández vem logo atrás (196 ações e 16 pressões).
- **Julián Álvarez:** pouco volume com bola (85 ações), mas é quem mais pressiona: 21,9 por 90, quase o dobro da média do time (11,8).
- **Lautaro** é o mais rápido com a bola: 0,9 s do domínio ao passe ou chute. **Di María** (2,4 s) e **Romero** (2,1 s) são os que mais seguram.
- **Messi** fica acima da média do time em ações (167 contra 153), perto da média em pressões (10,9) e segura um pouco mais a bola (1,9 s).
"""),
    md(r"""
## 8. Individual: top 20 da Copa (melhores e piores)

**Quem entra:** jogadores de frente (meias, pontas e centroavantes pela posição em que mais jogaram) com **270+ minutos** (3 jogos completos).
**Métricas por 90:** passes certos, finalizações, gols (sem pênalti), conduções progressivas, perdas de posse (desarmado + domínio errado; menos é melhor), ações para a área (passe ou condução que entra na área), dribles certos, xG (sem pênalti) e xA (modelo do Passo 01).
**Nota geral:** média dos percentis nas 9 métricas, entre os jogadores de frente. As cores da tabela são o percentil do jogador em cada métrica.
"""),
    py(r"""
jog = mj.tabela_jogadores(e, carregar_minutos(COMP, TEMP))
pos = zscore.comp.posicao_principal().query("competition_id == @COMP and season_id == @TEMP").set_index("player_id").grupo
jog["grupo"] = pos.reindex(jog.index)
frente = jog[jog.grupo.isin(["Meia", "Ponta", "Centroavante"])].copy()
pcts = pd.DataFrame({c: frente[f"{c}_p90"].rank(pct=True) if mj.MET_IND[c][1] else 1 - frente[f"{c}_p90"].rank(pct=True) for c in mj.MET_IND})
frente["nota"] = 100 * pcts.mean(axis=1)
print(f"{len(jog)} jogadores com 270+ minutos; {len(frente)} de frente (meia, ponta ou centroavante).")
melhores = frente.sort_values("nota", ascending=False).head(20)
piores = frente.sort_values("nota").head(20)
fig = mj.mapa_calor_tabela(melhores, "Top 20 jogadores de frente da Copa 2022 (maior nota geral)", frente, "jogadores de frente com 270+ minutos na Copa")
salvar_figura(fig, "copa_top20_melhores")
plt.show()
fig = mj.mapa_calor_tabela(piores, "Os 20 jogadores de frente com menor nota geral na Copa 2022", frente, "jogadores de frente com 270+ minutos na Copa")
salvar_figura(fig, "copa_top20_piores")
plt.show()
"""),
    py(r"""
messi = jog[jog.nome.str.contains("Messi")].index[0]
fig = mj.mapa_calor_jogador(e, messi, "Messi na Copa 2022: onde fez as ações com bola")
salvar_figura(fig, "messi_mapa_calor")
plt.show()
"""),
    md(r"""
**Leitura.** **Di María e Messi são os dois primeiros** da nota geral entre os 72 jogadores de frente. Di María tem o maior número de ações para a área (12,1 por 90) e de conduções progressivas (8,3).
Messi fica verde em quase tudo, menos em perdas de posse (5,5 por 90): **perde mais porque tenta mais**. O padrão se repete em Mbappé, Neymar e Musiala: quem mais dribla e conduz também mais perde a bola.

**Atenção ao Lautaro na lista dos piores.** Ele é o 1º em finalizações e xG por 90 (4,6 e 0,70), mas fez 0 gol, tem poucos passes e poucas conduções.
A nota dá **o mesmo peso às 9 métricas**. Por isso pune um centroavante por não ser meia (o mesmo acontece com Cristiano Ronaldo, Lewandowski e En-Nesyri).
É o problema da aula de **critérios com pesos por posição** (MCDA): o próximo passo é dar pesos diferentes por função, em vez de média simples.

## 9. Resumo do modelo de jogo e limites

| Fase | Como a Argentina jogou |
|---|---|
| Construção | curta e paciente: muito passe curto, pouco longo, muito tempo no terço médio |
| Progressão | recua para recomeçar (19% das posses voltaram ao 1º terço e depois chegaram); progride com troca curta, não com passe vertical |
| Finalização | muitas e boas: 3º maior xG por jogo, 4º maior xG por finalização |
| Pressão | não pressiona alto; pressiona forte logo depois de perder |
| Transição | quase não sofre contra-ataque (1,1% das perdas viraram finalização em 15 s); quando rouba, finaliza rápido |
| Defesa organizada | 2º menor xG sofrido; defende muito bem a bola nas costas, apesar de um bloco comprido |
| Bola parada | produtiva no ataque; na defesa cedeu pouco, mas sofreu 4 gols |

**Limites**
- **7 jogos** da Argentina e 3 a 7 das outras seleções: números de torneio curto oscilam muito com um jogo a mais ou a menos.
- **Pitch control sem velocidade:** com as fotos 360 abertas, todo jogador é tratado como parado; o modelo completo precisa de rastreamento.
- **Posse da StatsBomb:** recuperações rápidas sem domínio do adversário não contam como perda, o que reduz os números de "recuperou em 10 s".
- **Ritmo não é qualidade:** muitas ações por 90 podem ser só a posição (volante toca mais que centroavante). Comparar dentro da função.

Dados: StatsBomb Open Data.
"""),
]


PASSO_05 = [
    md(r"""
# Passo 05 — Análise de mercado: ranquear jogadores por posição com MCDA (aula de 21/12)

**Pergunta:** com vários critérios ao mesmo tempo, quem são os melhores de cada posição? E o que muda quando cada posição tem os seus pesos?

**MCDA** (métodos multicritério de apoio à decisão) organiza a escolha em três passos: **critérios → alternativas → ranking**.

| Pergunta da aula | O que foi feito aqui |
|---|---|
| Desempenho em uma temporada | 4 ligas de 2015/16 (Premier League, La Liga, Serie A e Ligue 1), jogadores com 900+ minutos |
| Critérios por categoria | as 5 da aula, com 19 métricas |
| Todos os critérios têm o mesmo peso? | não: pesos por posição |
| Como determinar os pesos? | AHP (comparação par a par) e CRITIC (tirados dos dados) |
| Desempenho compensatório ou não? | soma ponderada e TOPSIS (compensam) x veto (não compensa) |

**Para comparar dois jogadores pelo nome**, abra o notebook `Passo_06_comparar_dois_jogadores.ipynb`.

Dados: StatsBomb Open Data. O JSON original não é republicado. É a temporada mais completa dos dados abertos: serve para mostrar o **método**, não para indicar contratação hoje.
"""),
    py(r"""
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from src import mcda
from src.graficos import salvar_figura

b = mcda.base(mcda.LIGAS_2015, 900)
print(f"{len(b)} jogadores com 900+ minutos em {b.liga.nunique()} ligas")
display(b.groupby(["liga", "grupo"]).size().unstack()[mcda.POSICOES])
"""),
    md(r"""
## 1. Critérios

- Cada métrica é **por 90 minutos** e vira uma nota de 0 a 100: o **percentil entre os jogadores da mesma posição** nas 4 ligas (100 = o melhor, 50 = o meio).
- **Nota da categoria** = média das métricas dela.
- **Correção pela posse:** defesa e pressão são ajustadas pela posse do adversário (time que fica sem a bola defende mais), e a construção pela posse do próprio time.
- Pênalti fica fora de gols, finalizações e xG.
"""),
    py(r"""
display(pd.DataFrame([{"Categoria": cat, "Métricas": ", ".join(d.values())} for cat, d in mcda.CATEGORIAS.items()]).style.hide(axis="index"))
"""),
    md(r"""
## 2. Pesos: quanto vale cada categoria em cada posição

**AHP:** compara as categorias duas a duas ("para um zagueiro, defesa importa quanto mais do que ataque?"), de 1 (igual) a 9 (extremamente mais). A conta transforma as respostas em pesos.
A **razão de consistência (CR)** mostra se as respostas se contradizem: até 0,10 estão coerentes.

**Atenção: as comparações abaixo são uma proposta minha para o estudo.** No clube, quem responde é o decisor (treinador, diretor, analista). Para mudar, edite `JULGAMENTOS` em `src/mcda.py`.
"""),
    py(r"""
pesos = mcda.pesos_ahp()
fig = mcda.grafico_pesos(pesos, "Peso de cada categoria por posição (AHP)")
salvar_figura(fig, "mcda_pesos_ahp")
plt.show()
print("Razão de consistência (até 0,10 = coerente):", {p: f"{mcda.ahp(j)[1]:.3f}".replace(".", ",") for p, j in mcda.JULGAMENTOS.items()})
print("\nExemplo: as comparações do centroavante (linha em relação à coluna; 7 = a linha importa muito mais)")
display(mcda.matriz(mcda.JULGAMENTOS["Centroavante"]).round(2))
"""),
    py(r"""
critic = pd.DataFrame({p: mcda.critic(b[b.grupo == p]) for p in mcda.POSICOES}).T
fig = mcda.grafico_pesos(critic, "Peso de cada categoria por posição (CRITIC, tirado dos dados)")
plt.show()
"""),
    md(r"""
**Leitura.** O AHP separa bem as funções: ataque vale 50% para o centroavante e 4% para o zagueiro.
O **CRITIC** dá pesos parecidos para todas as posições (13% a 26%). Ele pesa mais a categoria em que os jogadores **mais se diferenciam**, e isso não é o mesmo que ser importante: chega a dar 25% para ataque num zagueiro.
**Decisão:** o ranking usa o AHP. O CRITIC fica como contraponto.

## 3. Ranking por posição

**Nota final** = soma das notas das 5 categorias, cada uma multiplicada pelo peso da posição. Vai de 0 a 100 e **não é porcentagem de acerto**.
"""),
    py(r"""
rank = {p: mcda.ranquear(b, p) for p in mcda.POSICOES}
display(pd.DataFrame({p: [f"{n} ({t}) {v:.0f}" for n, t, v in zip(r.nome.head(10), r.time, r.nota)] for p, r in rank.items()}, index=[f"{i}º" for i in range(1, 11)]))
for p in ["Centroavante", "Zagueiro"]:
    fig = mcda.grafico_ranking(rank[p], p, pesos.loc[p], fonte="4 ligas de 2015/16, 900+ minutos.")
    salvar_figura(fig, f"mcda_ranking_{p.lower()}")
    plt.show()
"""),
    md(r"""
**Leitura.** Os nomes fazem sentido para quem viu a temporada: Dybala, Higuaín e Ibrahimović entre os centroavantes; Umtiti, Thiago Silva e Koscielny entre os zagueiros; Neymar em 1º entre os pontas.
O caminho até a nota muda: Higuaín e Ibrahimović têm mais pontos vindos do ataque; Dybala compensa com criação e pressão e passa os dois.

## 4. Pesos iguais x pesos da posição

Quem sobe e quem desce entre os centroavantes quando a finalização passa a valer 50%:
"""),
    py(r"""
r = rank["Centroavante"].assign(sobe=lambda d: d.pos_nota_igual - d.pos_nota)
cols = {"nome": "Jogador", "time": "Time", "pos_nota_igual": "Colocação com pesos iguais", "pos_nota": "Colocação com pesos da posição", "sobe": "Posições ganhas"}
print("Do top 20 com pesos da posição, quem mais subiu:")
display(r[r.pos_nota <= 20].sort_values("sobe", ascending=False).head(5)[list(cols)].rename(columns=cols).style.hide(axis="index"))
print("Do top 20 com pesos iguais, quem mais caiu:")
display(r[r.pos_nota_igual <= 20].sort_values("sobe").head(5)[list(cols)].rename(columns=cols).style.hide(axis="index"))
print("Quantos nomes do top 10 são os mesmos nos dois rankings:",
      {p: len(set(x.nome[x.pos_nota <= 10]) & set(x.nome[x.pos_nota_igual <= 10])) for p, x in rank.items()})
"""),
    md(r"""
### O caso Lautaro (Copa 2022)

No Passo 04, com pesos iguais, o Lautaro ficou entre os 20 piores jogadores de frente da Copa, mesmo com o maior xG por 90. Aqui ele é comparado só com centroavantes (270+ minutos):
"""),
    py(r"""
copa = mcda.ranquear(mcda.base(mcda.COPA_2022, 270), "Centroavante")
c2 = {"nome": "Jogador", "time": "Seleção", "nota_igual": "Nota com pesos iguais", "pos_nota_igual": "Colocação", "nota": "Nota com pesos de centroavante", "pos_nota": "Colocação ", "veto": "Veto"}
display(copa[list(c2)].rename(columns=c2).style.hide(axis="index").format({"Nota com pesos iguais": "{:.0f}", "Nota com pesos de centroavante": "{:.0f}"}))
"""),
    md(r"""
**Leitura.** Com os pesos de centroavante, o Lautaro sobe do 16º para o 10º lugar entre 20, e o Giroud do 10º para o 3º.
O peso corrige parte da injustiça, não toda: o Lautaro cria e pressiona pouco e não fez gol, então fica no meio da lista. Com 20 jogadores e 3 a 7 jogos cada, é uma amostra pequena.

## 5. Compensatório ou não?

- **Soma ponderada e TOPSIS são compensatórios:** ir muito bem em uma categoria cobre ir mal em outra. O TOPSIS mede a distância até o "jogador ideal" (a melhor nota de cada categoria).
- **Veto é não compensatório:** se a nota for menor que 35 em uma categoria essencial (peso de 20% ou mais), o jogador sai da lista, por melhor que seja no resto. O 35 é o mesmo corte de "abaixo" do comparador do projeto.
"""),
    py(r"""
print("Concordância entre a soma ponderada e o TOPSIS (1 = mesma ordem):",
      {p: f"{x.nota.corr(x.topsis, method='spearman'):.2f}".replace(".", ",") for p, x in rank.items()})
v = pd.concat([x[x.veto != ""].head(2).assign(nota_min=lambda d: [l[l.veto.split(", ")[0]] for _, l in d.iterrows()]) for x in rank.values()])
c3 = {"grupo": "Posição", "nome": "Jogador", "time": "Time", "pos_nota": "Colocação sem veto", "veto": "Vetado em", "nota_min": "Nota nessa categoria"}
print("Os dois mais bem colocados de cada posição que o veto elimina:")
display(v[list(c3)].rename(columns=c3).style.hide(axis="index").format({"Nota nessa categoria": "{:.0f}"}))
"""),
    md(r"""
**Leitura.** Os dois métodos compensatórios dão quase a mesma ordem. O veto não mexe no top 10 de nenhuma posição, mas muda a lista logo abaixo.
Firmino seria o 15º entre os meias e sai por construção (nota 30); Cuadrado seria o 33º lateral e sai por defesa (nota 20).
É aqui que entra a decisão do clube: se o time quer um lateral ofensivo e tem cobertura, o Cuadrado não deveria ser vetado. **O veto é uma escolha de perfil, não uma verdade sobre o jogador.**

## 6. O ranking aguenta mudar os pesos?

Os pesos têm opinião dentro. Para testar, sorteio 2.000 conjuntos de pesos com até 30% de variação para mais ou para menos e conto em quantos o jogador continua no top 10.
"""),
    py(r"""
est = {p: mcda.estabilidade(b, p) for p in mcda.POSICOES}
display(pd.DataFrame({p: [f"{x.nome[i]} {est[p][i]:.0f}%" for i in x.index[:12]] for p, x in rank.items()}, index=[f"{i}º" for i in range(1, 13)]))
print("Jogadores que ficam no top 10 em praticamente todos os sorteios:", {p: int((s >= 99.5).sum()) for p, s in est.items()})
"""),
    md(r"""
**Leitura.** Em cada posição, de 5 a 9 nomes ficam no top 10 em praticamente todos os sorteios: esses não dependem do peso exato. Por volta do 10º lugar a ordem troca bastante, então **não faz sentido discutir a diferença entre o 9º e o 11º**.

## 7. Limites

- **Dados de 2015/16:** é estudo de método. Para o mercado de hoje é preciso base atual (o projeto do Cruzeiro usa a API-Football, que não tem pressão nem posição do lance).
- **Os pesos são uma proposta** e precisam do decisor. Mudou o perfil buscado, muda o ranking.
- **As 4 ligas entram com o mesmo nível:** uma nota na Ligue 1 vale o mesmo que uma na Premier League. Isso favorece quem joga em time dominante de liga mais fraca.
- **A posição é a mais jogada em minutos:** o Kanté aparece como meia, e com os pesos de meia ele é punido (o notebook de comparação deixa trocar os pesos).
- **Preço, idade, contrato e lesões ficam de fora:** os dados abertos não trazem. O ranking é uma lista para o analista olhar no vídeo, não uma decisão.

Dados: StatsBomb Open Data.
"""),
]

PASSO_06 = [
    md(r"""
# Passo 06 — Comparar dois jogadores pelo nome

**Como usar** (VS Code, kernel `machine_learning`): rode as duas células abaixo. No painel, digite parte do nome em **Jogador A** e **Jogador B** (sem acento funciona), clique no jogador em cada lista e aperte **Comparar**.

- **Base:** 4 ligas da Europa em 2015/16 (1.256 jogadores com 900+ minutos) ou Copa do Mundo 2022 (270+ minutos).
- **Pesos de:** qual posição define a nota final. O padrão é a posição do jogador A.
- Goleiros não entram.
"""),
    py(r"""
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from IPython.display import display

from src import mcda
from src.graficos import salvar_figura
"""),
    py(r"""
mcda.painel_comparar()
"""),
    md(r"""
(Se aparecer só um texto no lugar dos botões, confira se o kernel no canto superior direito é o `machine_learning` e rode a célula de novo.)

## Sem botões: troque os nomes na primeira linha
"""),
    py(r"""
JOGADOR_A, JOGADOR_B, PESOS_DE = "Kanté", "Modrić", None        # PESOS_DE: None = posição do jogador A; ou "Volante", "Meia"...

b = mcda.base(mcda.LIGAS_2015, 900)                             # Copa 2022: mcda.base(mcda.COPA_2022, 270)
fig, tabela = mcda.comparar(b, JOGADOR_A, JOGADOR_B, PESOS_DE)
salvar_figura(fig, "comparar_kante_modric" if (JOGADOR_A, JOGADOR_B) == ("Kanté", "Modrić") else "comparar_ultimo")
plt.show()
display(tabela.style.hide(axis="index"))
"""),
    md(r"""
## Como ler

- **Gráfico:** cada linha é uma métrica. Mais à direita = melhor entre os jogadores da mesma posição. O ponto grande é a média da categoria. A linha tracejada é o meio da posição.
- **Tabela:** o valor por 90 minutos e a colocação de cada um na própria posição ("13º de 160"). "Parecidos" = diferença menor que 10 pontos.
- **Nota final:** junta as 5 categorias com os pesos da posição (Passo 05). Não é porcentagem de acerto.
- **Exemplo Kanté x Modrić:** com pesos de meia, o Modrić ganha por 62 a 40. Com pesos de volante, o Kanté passa por pouco: 57 a 55. O melhor depende da função que o time procura.
- **Posições diferentes:** cada jogador é medido contra a própria posição, então a comparação perde precisão.

Dados: StatsBomb Open Data.
"""),
]


if __name__ == "__main__":
    import sys
    alvo = sys.argv[1:]
    for nome, cel, kernel in [("Passo_01_xa_assistencia_esperada.ipynb", PASSO_01, "python3"),
                              ("Passo_02_relatorio_ofensivo_mapas.ipynb", PASSO_02, "machine_learning"),
                              ("Passo_03_defesa_zscore_pizza.ipynb", PASSO_03, "python3"),
                              ("Passo_04_modelo_de_jogo_argentina_2022.ipynb", PASSO_04, "machine_learning"),
                              ("Passo_05_mcda_ranking_por_posicao.ipynb", PASSO_05, "machine_learning"),
                              ("Passo_06_comparar_dois_jogadores.ipynb", PASSO_06, "machine_learning")]:
        if not alvo or any(nome.startswith(a) for a in alvo):
            salvar(nome, cel, kernel)
