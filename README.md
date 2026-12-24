# StatsBomb Open Data: limpeza, métricas e xA

Laboratório de método do projeto de scouting: 4.235 partidas e 14,8 milhões de eventos da StatsBomb, limpos em camadas
(bruto → limpo → consumo), com métricas por jogador e um modelo de **xA (assistência esperada)** validado.

<img src="referencias/imagens/statsbomb_logo_capa.png" alt="StatsBomb" width="260">

Fonte dos dados: **[StatsBomb Open Data](https://github.com/statsbomb/open-data)**. O JSON original e as tabelas tratadas não são republicados aqui: baixe na fonte e rode os scripts.

Estudo de método, com parte dos exercícios inspirada nas aulas da Futebol Interativo (Ciência de Dados). Projeto irmão, com jogadores do mercado brasileiro: [contratacoes-cruzeiro](https://github.com/felipesoares-dados/contratacoes-cruzeiro).

## Copa de 2022: painel e apresentação

Como a Argentina foi campeã, em linguagem simples e nas cores da seleção:

- **[Apresentação em PDF](relatorios/slides/Copa_2022_como_a_Argentina_foi_campea.pdf)**, 9 slides: o caminho, o jeito de jogar, as finalizações, a reação à perda da bola, o espaço em campo, o ritmo dos jogadores e Messi x Mbappé.
- **[Painel interativo](https://felipesoares-dados.github.io/statsbomb-analise/painel_copa/)**: compara duas das 32 seleções, analisa cada um dos 680 jogadores que entraram em campo, compara dois jogadores e mostra os melhores da Copa. Abre direto no navegador.

A Argentina foi a 2ª que menos deixou o rival finalizar e a 3ª em gols esperados por jogo. Teve cinco pênaltis a favor durante os jogos; sem contar pênaltis de ninguém, é a 6ª em gols esperados.

![O jeito de jogar da Argentina comparado com as outras seleções](relatorios/slides/Copa_2022/slide_3_jeito_de_jogar.png)

## Resultados até agora

**xA por modelo** ([Passo_01](notebooks/Passo_01_xa_assistencia_esperada.ipynb))
- 4,1 milhões de passes avaliados fora da amostra (partidas pares treinam, ímpares testam e vice-versa).
- Separa o passe que vira chute com AUC **0,94** (0,5 = acaso) e reduz o erro em 18,5% contra o modelo burro (média).
- Calibrado: soma do xA 7.363 x 7.450 do xG real (1,2%). Nos passes mais perigosos (acima de 0,1) exagera uns 10%.
- Por jogador, correlação 0,91 com o xA do chute; o modelo tira o efeito do colega que finaliza bem ou mal.

![Calibração do xA](relatorios/imagens/xa_calibracao.png)

**Relatório ofensivo com mapas** ([Passo_02](notebooks/Passo_02_relatorio_ofensivo_mapas.ipynb), kernel `machine_learning`)
- Painel com botões: liga e temporada (80 competições-temporada, 3.961 jogos) → jogo → time → jogador (ou o time inteiro) → mapas.
- 7 mapas: rede de passes, passes (certo, errado, progressivo), finalizações (tamanho = xG), dribles, conduções, perdas de posse e mapa posicional (% das ações por zona); tabela com totais, por 90 e percentuais; salva PNG.
- Só com dados de evento: a API-Football e o ogol não têm x, y nem passador → recebedor, então esses mapas não existem para Brasileirão e Copinha.

![Relatório ofensivo: Neymar na Copa de 2022](relatorios/imagens/relatorio_ofensivo_exemplo.png)

**Ações defensivas, z-score e pizza** ([Passo_03](notebooks/Passo_03_defesa_zscore_pizza.ipynb), material da aula de 21/12 portado de R para Python)
- Cada ação defensiva marcada como certa, errada ou sem desfecho (duelo, interceptação, goleiro, recuperação, bloqueio, corte, foi driblado); 1,1 milhão de ações com desfecho em 81 competições-temporada (`scripts/sb_07_defesa.py`).
- Achado: pela regra da aula, só 24% dos cortes contam como certos, o que derruba a taxa de zagueiros de time que defende baixo (Robert Huth, Leicester 2015/16: 37% com cortes, 68% sem).
- Z-score por posição e temporada (a aula usa todos os jogadores juntos) e a pizza do jogador na mesma escala da aula.

![Pizza do Kanté, Premier League 2015/16](relatorios/imagens/pizza_kante_2015.png)

**Modelo de jogo da campeã: Argentina na Copa 2022** ([Passo_04](notebooks/Passo_04_modelo_de_jogo_argentina_2022.ipynb), aulas de 21/12)
- Comparada com as 32 seleções, fase por fase: construção curta e paciente (2º maior tempo com a bola; 19% das posses no terço médio voltam ao 1º terço e depois chegam), 3º maior xG por jogo e 2º menor xG sofrido.
- Não pressiona alto (PPDA no meio da tabela), mas contrapressiona forte: o adversário finalizou em até 15 s em só 1,1% das perdas (3º menor).
- Pitch control com as fotos 360 (49 mil passes; modelo de tempo até a bola, sem velocidade, que a 360 aberta não tem), ritmo dos jogadores contra a média do time e top 20 da Copa em tabela-mapa de calor.

![Pitch control da Argentina](relatorios/imagens/arg_pitch_control.png)

**Ranking de jogadores por posição com MCDA** ([Passo_05](notebooks/Passo_05_mcda_ranking_por_posicao.ipynb)) e **comparador de dois jogadores pelo nome** ([Passo_06](notebooks/Passo_06_comparar_dois_jogadores.ipynb))
- 1.256 jogadores de 4 ligas em 2015/16, 19 métricas em 5 categorias e pesos por posição (AHP com teste de consistência; CRITIC como contraponto). Os pesos são uma proposta, para o decisor revisar.
- Compensatório (soma ponderada, TOPSIS) x não compensatório (veto), e teste de estabilidade: de 5 a 9 nomes por posição ficam no top 10 mesmo com os pesos variando 30%.
- Kanté x Modrić: com pesos de meia, Modrić 62 a 40; com pesos de volante, Kanté 57 a 55.

![Kanté x Modrić](relatorios/imagens/comparar_kante_modric.png)

**Outras peças**
- Comparador "o jogador está rendendo?": percentis contra os pares da mesma posição e competição (`scripts/sb_05_comparar.py`).
- Controle de espaço com o 360: o passe que termina no espaço da defesa acerta 52%, contra 93% no do ataque (`scripts/sb_06_espaco_360.py`).
- Consultas SQL nos parquet com DuckDB ([consultas_sql_duckdb](notebooks/consultas_sql_duckdb.ipynb)).

## Estrutura

```
├── README.md
├── requirements.txt
├── dados/                    <- fora do repositório público
│   ├── limpos/               <- camada 2: uma tabela por tipo de arquivo, metros, tipos leves
│   └── consumo/              <- camada 3: eventos com colunas de análise + tabelas por jogador
├── notebooks/
│   ├── Passo_01 ...          <- análises numeradas (gerados por scripts/construir_notebooks.py)
│   ├── consultas_sql_duckdb.ipynb
│   └── src/                  <- código compartilhado: config (caminhos, cores), auxiliares (SQL), graficos (campo), relatorio (mapas + painel), zscore (z-score + pizza), modelo_jogo (métricas de time), pitch_control (360), mcda (ranking e comparador)
├── referencias/
│   ├── 02_regras_de_limpeza.md   <- regras, decisões e conferências
│   └── xa_modelo_validacao.json
├── painel_copa/              <- painel da Copa de 2022 (index.html abre no navegador)
├── relatorios/               <- páginas e tabelas; imagens/ com as figuras; slides/ com a apresentação da Copa
└── scripts/                  <- sb_01 esquema → sb_02 limpeza → sb_03 métricas → sb_04 xA → sb_05 comparador → sb_06 360 → sb_07 defesa; copa_* = painel e slides da Copa
```

| Notebook | O que mostra |
|---|---|
| Passo_01 | xA: coleta, limpeza, nulos, outliers, exploração, modelo x modelo burro, calibração, resultado e limites |
| Passo_02 | Relatório ofensivo com mapas de campo: painel com filtros, 7 mapas, exemplos (Neymar e Brasil na Copa de 2022), o que não dá sem dados de evento |
| Passo_03 | Aula de 21/12 (R → Python): sucesso das ações defensivas, z-score por posição x percentil, pizza do jogador (Kanté 2015/16) |
| Passo_04 | Modelo de jogo da Argentina campeã (Copa 2022): construção, progressão, pressão, transições, defesa, bola parada, pitch control, ritmo e top 20 |
| Passo_05 | MCDA: critérios por categoria, pesos por posição (AHP x CRITIC), ranking, veto e estabilidade |
| Passo_06 | Painel para comparar dois jogadores pelo nome (4 ligas 2015/16 ou Copa 2022) |

## Como rodar

```powershell
pip install -r requirements.txt
python -X utf8 scripts\construir_notebooks.py           # recria os notebooks
python -X utf8 -E scripts\executar_notebooks.py Passo_01  # executa e salva as saídas (cada notebook usa o kernel gravado nele)
```

O pipeline de dados roda em ordem: `sb_02_limpar.py tudo`, `sb_03_consumo.py`, `sb_04_xa_modelo.py` (com scikit-learn),
`sb_04b_xa_jogadores.py`, `sb_06_espaco_360.py`, `sb_07_defesa.py`. Antes, baixe o [open-data](https://github.com/statsbomb/open-data) e aponte a pasta `data` na variável de ambiente `STATSBOMB_DATA`. Os Passos 02, 04, 05 e 06 usam um ambiente com `mplsoccer` e `ipywidgets` (kernel `machine_learning`).

O painel da Copa: `copa_espaco.py`, `copa_dados.py` e `copa_gerar.py`. Os slides: `copa_slides.py` e `copa_slides_pagina.py` (este usa `pymupdf`).

## Limites conhecidos

- Várias competições da base aberta têm só os jogos de um time (La Liga = Barcelona). Comparação justa só em competição completa.
- O xA não vê a posição dos defensores (o 360 cobre só parte dos jogos).
- Não há Brasileirão nos dados abertos: o método é testado aqui e aplicado ao mercado brasileiro com a API-Football no projeto [contratacoes-cruzeiro](https://github.com/felipesoares-dados/contratacoes-cruzeiro).

## Licença

O código deste projeto está sob a licença [MIT](LICENSE): pode ser usado e adaptado, mantendo o crédito.
Os dados e o logo são da StatsBomb e **não** entram nessa licença; valem os termos do [StatsBomb Open Data](https://github.com/statsbomb/open-data).

Autor: Felipe Soares (estudos de ciência de dados). Dados: StatsBomb.
