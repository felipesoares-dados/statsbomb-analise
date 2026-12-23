# Regras de limpeza e métricas — StatsBomb Open Data

Fonte: StatsBomb Open Data (`futebol/open-data`). Qualquer análise publicada precisa citar **StatsBomb** e usar o logo deles (termos no README do repositório). O JSON bruto não é republicado.

Documentação usada: `futebol/open-data/doc/` (Events v4.0.0, Matches v3.0.0, Lineups v2.0.0, 360 Frames v1.0.0, Competitions v2.0.0, Specification v1.1). Os slides da aula (curso Futebol Interativo) não são republicados.

## Camadas (aula "Camadas de dados", opção 3: por nível de consumo)

| Camada | Onde | O que tem |
|---|---|---|
| 1. Bruto | `open-data/data` (cópia do repositório da StatsBomb) | JSON original, nunca alterado |
| 2. Limpo | `dados/limpos/` | uma tabela por tipo de arquivo, todas as colunas, metros, tipos leves |
| 3. Consumo | `dados/consumo/` | eventos com as colunas de análise + tabelas por jogador (partida e temporada) |

## Camada 2: regras de limpeza (`scripts/sb_02_limpar.py`)

| Regra | O quê | Por quê (desafio do slide) |
|---|---|---|
| R1 | Todas as colunas sempre. O esquema vem de uma varredura completa dos 4.235 arquivos (`sb_01_esquema.py`, salva em `esquema_eventos.json`), e toda tabela sai com as mesmas colunas, mesmo vazias | a ausência de uma coluna num jogo não pode quebrar a análise de outro |
| R2 | Colunas com vários dados são separadas: `location [x, y, z]` vira `location_x_m`, `location_y_m`, `location_z_m` (o mesmo para `pass_end_location`, `carry_end_location`, `shot_end_location`, `goalkeeper_end_location`) | "colunas com múltiplos dados (localização da ação)" |
| R3 | Jardas → metros (× 0,9144 nos dois eixos) em toda coordenada e em `pass_length`. A coluna original em jardas **fica** (como no código da aula) e a versão em metros ganha o sufixo `_m`. O campo vira 109,7 × 73,2 m. **Diferença em relação ao exemplo da aula**, que reescala para 105 × 68 (x × 105/120, y × 68/80): as marcações da StatsBomb são em jardas reais (área de 18 jd = 16,46 m; real 16,5 m). Reescalar cada eixo com um fator diferente encolhe a área para 15,75 × 37,4 m e distorce ângulos e distâncias, que pesam no xG, no xA e na distância ao gol. A altura do chute (z) também usa × 0,9144. **Prova:** na final de 2022, os pênaltis aparecem a 12 jardas = **11,0 m**, a distância oficial. Com a escala 105/120, dariam 10,5 m. O próprio código da aula usa × 0,9144 no comprimento do passe e 105/120 nas coordenadas, o que deixa o comprimento incoerente com as coordenadas | "localização em jardas, não metros" |
| R4 | `timestamp` "00:12:34.567" vira `timestamp_s`, em segundos dentro do período | texto não serve para fazer contas |
| R5 | A StatsBomb só grava os booleanos quando são verdadeiros. Eles viram **False** no evento do tipo dono do campo (por exemplo, `pass_cross` = False num passe sem cruzamento) e ficam **nulos** onde não se aplicam (`pass_cross` num chute). `under_pressure`, `off_camera`, `out` e `counterpress` viram False em todo evento | separar "não aconteceu" de "não se aplica" |
| R6 | Inteiros no menor tipo seguro: período e segundo em int8; minuto, índice, posse e códigos de opção (tipo de evento, padrão de jogo, posição, resultado...) em int16; ids de cadastro (jogador, time, partida) em int32. Antes de gravar, o script confere se cada valor cabe no tipo e para com aviso se não couber. Textos repetidos viram categoria (dicionário no parquet). Números decimais em float32. A camada 3 mantém esses tipos (o pandas transformaria inteiro com vazio em float64) | reduzir o tamanho em disco e na RAM |
| R7 | Listas de objetos viram tabelas próprias: freeze frame do chute (`eventos_freeze_frame/`), escalação tática (`eventos_taticas.parquet`), 360 (`three_sixty/`). O `id` do evento faz a ligação | uma célula não deve guardar uma tabela inteira |
| R8 | Parquet zstd 19, conferido depois de salvo (linhas e colunas batem) | padrão do projeto para dados pesados |
| R9 | Nomes `home_team_home_team_id` e `competition_competition_id` viram `home_team_id` e `competition_id` | nomes repetidos atrapalham |
| R10 | 274 arquivos de eventos não aparecem em `data/matches`. Ficam em `eventos/sem_partida.parquet`, sem competição, temporada ou mandante | não descartar dados sem motivo |

**Nomes de jogador** (exemplo do slide: "Luis Pinto" × Luiz Gustavo Almeida Pinto): a StatsBomb grava o nome completo (`player_name`). A escalação traz o apelido (`player_nickname`, por exemplo "Pedri"). Na camada 3 vem `jogador_apelido` = apelido, ou o nome completo quando não há apelido. Para cruzar com outras fontes (ogol, API-Football) é preciso uma **tabela de ids** (MasterID, como na aula de fontes de dados). Não se cruza por nome.

## Camada 3: colunas de análise (`scripts/sb_03_consumo.py`)

O campo da StatsBomb já vem **orientado para o ataque de quem faz a ação** (o gol adversário fica sempre em x = 109,73 m).

| Coluna | Definição |
|---|---|
| `mandante` | True se o time do evento é o mandante da partida |
| `placar_time`, `placar_adv`, `saldo_no_momento` | gols de cada lado **antes** do evento. O gol contra conta para quem se beneficia (evento "Own Goal For"). A disputa de pênaltis (período 5) não conta |
| `game_state` | ganhando / empatando / perdendo (categórica ordenada). Diferença em relação ao exemplo da aula (soma acumulada que inclui a linha atual): aqui o placar é o de **antes** do lance, então o próprio chute do gol ainda aparece como "antes do gol"; e os pênaltis da disputa não mudam o placar |
| `dist_gol_m` | distância euclidiana do evento ao centro do gol adversário (109,73; 36,58 m) |
| `placar_casa`, `placar_fora` | placar mandante × visitante antes do lance (como `home_goals`/`away_goals` da aula; -1 nas partidas sem ficha) |
| `relogio_s` | minuto × 60 + segundo (o `game_clock` da aula) |
| `dist_gol_jd` | distância ao gol na unidade original, em jardas |
| `dist_gol_fim_m` | idem, a partir do ponto final do passe ou da condução |
| `na_area` | evento dentro da grande área adversária (x ≥ 93,27 m e 16,46 ≤ y ≤ 56,69 m) |
| `para_area` | ("to_box" da aula) passe que **não é cruzamento**, começa **fora** e termina **dentro** da área adversária (ponto pretendido, mesmo se errado) |
| `lado_time`, `adversario` | "home"/"away" e o nome do time adversário (o adversário também sai nas partidas sem ficha) |
| `entrada_area` | passe (inclusive cruzamento) ou condução que começa fora e termina dentro da área |
| `passe_certo` | passe sem `pass_outcome` (a StatsBomb só grava o outcome quando o passe falha) |
| `passe_progressivo` | **True/False** em todo passe de bola rolando. Regra Wyscout em metros: aproxima a bola do gol em ≥ 30 m (começa e termina no próprio campo), ≥ 15 m (cruza o meio-campo) ou ≥ 10 m (começa e termina no campo adversário). Ficam de fora escanteio, falta, tiro de meta, lateral e saída de bola |
| `passe_progressivo_certo` | progressivo e certo |
| `conducao_progressiva` | mesma regra aplicada às conduções (Carry) |
| `xa_chute` | xG do chute que o passe gerou (0 se não gerou chute). É o xA "observado" |
| `xa_modelo` | xA esperado pela **localização e tipo** do passe (`sb_04_xa_modelo.py`). Modelo de gradient boosting com perda Poisson. Alvo: `xa_chute`. Entradas: início, fim, distância, ângulo, altura, tipo, parte do corpo, técnica, cruzamento, cut-back, inversão, pressão, padrão de jogo. Previsão fora da amostra (metades de partidas par/ímpar), comparada com o modelo burro (média). Resultado em `xa_modelo_validacao.json` |
| `jogador_apelido` | apelido da escalação, ou o nome completo |

### Game state: o jogador muda o comportamento quando o time está perdendo?

A coluna `game_state` é só o contexto de cada lance. A pergunta é respondida comparando o jogador **com ele mesmo** em cada situação, por 90 minutos:

1. **Minutos em cada situação** (`minutos_por_estado`): o tempo em campo de cada jogador é dividido nos gols da partida. O relógio da StatsBomb volta a 45 no 2º tempo, então o tempo é convertido em contínuo (duração real de cada período em sequência), com acréscimos e prorrogação. A disputa de pênaltis não conta.
2. **Ações em cada situação**: passes, passes progressivos, passes longos (≥ 32 m), cruzamentos, conduções progressivas, entradas na área, chutes, xG, xA, pressões, recuperações, interceptações, dribles. Também a **altura média** das ações com bola (x médio, em metros): mostra se o jogador joga mais adiantado.
3. **Comparação** (`jogador_muda_quando_perde.parquet`): perdendo × não perdendo (empatando + ganhando), por 90 minutos, com um z para cada métrica. Dado o total de ações, a fração feita "perdendo" deveria acompanhar a fração de minutos perdendo. |z| ≥ 1,96 indica diferença improvável de ser acaso. Só entra quem tem pelo menos 90 minutos em cada lado. Como são muitas métricas e jogadores, alguns z altos aparecem por acaso: é uma **pista para ver no vídeo**, não prova.

Cuidado de leitura: quando o time perde, o adversário costuma recuar. Parte da mudança é do jogo, não do jogador. Por isso vale comparar o jogador com os companheiros de time na mesma situação.

### Gols decisivos e grandes chances (comparado ao exemplo da aula)

| Métrica | Aqui | No exemplo da aula |
|---|---|---|
| `gols_empate` | gol marcado quando o time perdia por 1 | não tinha |
| `gols_desempate` | gol marcado com o jogo empatado (põe o time na frente) | `is_decisive_goal` (antes D ou L, depois W) |
| `gols_decisivos` | empate + desempate | só o desempate |
| `grandes_chances` | chutes com xG ≥ 0,2 | `big_chances_created` (o nome diz "criadas", mas conta chutes do próprio jogador) |
| `passes_para_chute` | passe que gerou chute (shot_assist OU goal_assist) — **igual ao `is_chances_created` corrigido da aula** |
| `pre_assistencias` | o passe certo anterior, mesmo time e posse, que chegou em quem deu a assistência (second assist). Na final de 2022: Julián Álvarez (gol de Di María) e Mbappé (gol do Thuram→Mbappé) |
| `assistencias_decisivas` | assistência para gol de empate ou desempate (equivale ao `is_chances_created_decisive` da aula, mas só para gol) |
| `duelos_aereos`, `duelos_aereos_ganhos` | ganho = `aerial_won` em passe, afastamento, chute ou domínio; perdido = Duel "Aerial Lost". A aula só soma os ganhos |
| `pct_duelos_aereos_ganhos` | na tabela por temporada: ganhos ÷ disputados × 100, só com 5+ duelos (taxa, não vai para por 90) |
| `grandes_chances_criadas` | passes que geraram um chute com xG ≥ 0,2 | não tinha |
| `passe_progressivo` | regra Wyscout (aproxima do gol 30/15/10 m, só bola rolando) | `length_m > 20`, que conta também passe longo para trás ou para o lado |
| normalização | `_p90` por 90 minutos (minutos reais da escalação) **e** `_pj` por jogo, igual à aula | por partida (`_per_match`, `chances_created_pg`). Por jogo, quem entra aos 80' pesa igual a quem joga 90: usar `_p90` para comparar jogadores |

Conferência na final de 2022: Mbappé 3 gols (2 de empate), Messi 2 (2 de desempate), Di María 1 (2 a 0, não decisivo).

**A disputa de pênaltis fica fora de todas as métricas de jogador** (gols, chutes, xG): não é jogo jogado.

### Tabelas por jogador

- `jogador_partida.parquet`: minutos e totais por jogador e partida. Minutos: entrada = menor `from` da escalação; saída = `to` da linha que termina em substituição ou expulsão; quem não saiu joga até o fim (sem pênaltis). As linhas de saída e volta por lesão têm horários inconsistentes na fonte, por isso não entram no cálculo.
- `jogador_temporada.parquet`: totais e valores **por 90 minutos** (`*_p90`) por competição e temporada.
- `jogador_game_state.parquet`: o mesmo, separado em perdendo / empatando / ganhando, com os minutos de cada situação.
- `jogador_muda_quando_perde.parquet`: a comparação perdendo × não perdendo (ver acima).

## Limitações conhecidas

- Os dados abertos são uma **amostra escolhida pela StatsBomb**: temporadas inteiras de poucas ligas, mais jogos de Messi no Barcelona, Copas e Euros. Não representam uma liga média e não têm Brasileirão.
- `passe_progressivo` usa a regra da Wyscout, uma das várias definições de mercado (FBref/StatsBomb usam outra). Ao comparar com um site, confira a definição usada lá.
- O xA por modelo herda o xG da StatsBomb como alvo.


## Otimizações da aula aplicadas ao projeto local (parquet em vez de BigQuery)

| Aula (dbt/BigQuery) | Aqui |
|---|---|
| Partição por `competition_id` | um arquivo parquet por competição/temporada (`dados/limpos/eventos/{comp}_{temp}.parquet`) |
| Clusterização por competição, temporada, jogador | linhas ordenadas por partida, período e índice; grupos de 30 mil linhas, então o parquet pula blocos ao filtrar |
| Tabela incremental (só temporadas novas) | ainda não: hoje o pipeline reprocessa tudo (~1 h). Próximo passo: pular os arquivos de temporada que já existem e cuja origem não mudou |
| Formato wide × long | as tabelas de jogador são wide (prontas para painel). O formato long sai de um `melt` quando for preciso empilhar métricas novas |
| Mapping entre servidores (views) | é a tabela MasterID das camadas de dados: ligar o id da StatsBomb aos ids do ogol e da API-Football. Ainda não feito |


## Limitação: zagueiro e ações sem bola (aula, 18/12/2026)

Dado de evento registra ações **com bola**. O zagueiro trabalha muito **sem bola**: posiciona, fecha espaço, impede a bola nas costas.
Por isso o dado tende a valorizar o zagueiro que tem mais ações (às vezes porque é mais exigido) e não o que previne as ações.

O que fazer no projeto:
1. **Avisar na página** do comparador para zagueiro, volante e goleiro (feito em `sb_05_comparar.py`).
2. **Ajuste pela posse do adversário** (PAdj): ações defensivas por 30 min de posse do adversário, para não premiar quem joga em time que só defende.
3. **Dentro e fora de campo (on/off)**: xG sofrido pelo time por 90 com o zagueiro em campo e sem ele.
4. **Zona do zagueiro**: passes do adversário completados nas costas do lado dele (fim do passe atrás da linha, no corredor dele), por 90. Quanto menos, melhor.
5. **Dados 360** (426 jogos): altura da linha defensiva, distância até o atacante mais perto quando o passe sai, compactação da linha. Mede o posicionamento que o evento não vê.
6. **Qualitativo**: marcação no vídeo (cobertura, antecipação, comunicação). É a parte das perguntas ao analista de desempenho.


## Ações sem bola: tracking, 360 e pitch control (aula, 18/12/2026)

- **Tracking**: posição de todos os jogadores e da bola, cerca de 25 a 30 vezes por segundo. É o dado mais caro. Para cruzar com eventos é preciso **sincronizar** os relógios (cada fonte marca o lance num instante um pouco diferente) e achar o quadro mais perto de cada evento.
- **Pitch control**: divide o campo entre os jogadores pelo tempo que cada um levaria para chegar a cada ponto (distância, velocidade e direção). Um zagueiro que "fecha a janela" entre ele e o lateral aparece como espaço controlado pela defesa onde a bola passaria.
- **O que temos**: a StatsBomb 360 (426 jogos) é uma foto por evento, não um vídeo. Traz a posição dos jogadores visíveis, mas **sem identificar quem é quem** (só marca colega, autor do lance e goleiro) e sem velocidade.
  - Dá para fazer: um pitch control **estático** (jogadores parados, velocidade igual para todos), altura e compactação da linha, maior buraco entre os defensores no momento do passe, espaço atrás da linha. Tudo **no nível do time**.
  - Não dá para fazer: atribuir o espaço fechado a um zagueiro específico, porque os jogadores não têm nome no 360 aberto.
- **Tracking fica fora por decisão do Felipe (18/12/2026)**: complexo demais, exigiria os mesmos jogos nas duas fontes para sincronizar e passa do limite do computador. O projeto fica com o 360 no nível do time.

### Teste do controle de espaço (360), temporada 7_108 — 18/12/2026
- 21.894 passes com bola rolando e foto 360 (58 s).
- Validação: passe que termina mais perto de um **atacante**: 94,9% certos. Mais perto de um **defensor**: 58,2% certos. A métrica separa bem.
- Passe nas costas da linha: 60,6% certos, contra 93,2% dos demais.
- Valores típicos (mediana): linha a 35,9 m do próprio gol, 29,5 m de largura, bloco de 22,3 m, maior buraco de 13,3 m, defesa cobre 79,5% da faixa atrás da linha.

## JSON original apagado do computador (18/12/2026)
- Conferido antes: 14.874.171 eventos no JSON = no parquet, ids únicos; 426 jogos 360; escalações e partidas em parquet.
- Apagadas de vez as pastas `futebol/open-data/data/events`, `three-sixty`, `lineups` e `matches` (~16 GB; não cabiam na Lixeira do E:, limite 9,7 GB).
- **Como recuperar**: a pasta `futebol/open-data/.git` (7,4 GB) foi mantida. Para recriar os arquivos:
  `git -C open-data checkout -- data`
- `three-sixty/3845506.json` vem corrompido do próprio repositório da StatsBomb (1 foto perdida de 2.762).

## Comparador (sb_05_comparar.py) — teste 18/12/2026
- Mahrez, Premier League 2015/16 (temporada completa, 72 pontas como pares): acima do nível, percentil mediano 78; gols 0,49 por 90 (17 gols em ~3.100 min, bate com a temporada real).
- Torneio curto: o mínimo de minutos vira 40% do máximo jogado no torneio (Copa 2022: Vinícius Júnior contra 18 pontas).
- Cuidado: em várias competições a StatsBomb aberta só tem os jogos de um time (ex.: La Liga = jogos do Barcelona). Os pares aí são só quem enfrentou esse time. Comparação justa só em competição completa (Premier League 2015/16, Copas, Euros, Bundesliga 2023/24 etc.).

## xA do modelo — versão final (18/12/2026)
- 1ª rodada: a Poisson com folhas pequenas explodiu em passes raros dentro da pequena área (xA até 23.579). Corrigido com min_samples_leaf=300, l2=1,0 e teto 0,95.
- Resultado fora da amostra (4.103.274 passes): MSE 18,5% menor que o modelo burro (média); AUC 0,94 para "o passe gerou chute"; soma do xA do modelo 7.363 contra 7.450 do xG real dos chutes (diferença de 1,2%: bem calibrado); nenhum passe no teto.
- Coluna `xa_modelo` em `dados/consumo/eventos/*.parquet`. As tabelas por jogador ainda usam `xa_chute`.
- 18/12: `sb_04b_xa_jogadores.py` leva `xa_modelo` para jogador_partida e jogador_temporada (total, _p90, _pj). Rodar de novo sempre que o sb_03 for refeito. Somas conferidas: 7.362,6 nos eventos = nas duas tabelas.
- Conferência: correlação por 90 entre xa_modelo e xa_chute = 0,91 (3.269 jogadores com 900+ min). Premier League 2015/16, maiores xA do modelo por 90: De Bruyne 0,35, Özil 0,32 (19 assistências), Willian, Cazorla, Payet.
- O comparador usa xa_modelo. Mahrez caiu de percentil 93 (xA do chute) para 69 (modelo): parte do xA dele vinha de chutes bons dos colegas, não só do passe.

## Consultas em SQL (19/12/2026)
- `notebooks/consultas_sql_duckdb.ipynb`: DuckDB 2.0.1 no Python do sistema lê os parquet direto com SQL (sem banco). 7 exemplos: DESCRIBE, competições, ranking de xA, JOIN, eventos de um jogo, a pasta inteira de eventos (14,8 mi) como VIEW, COPY para CSV. Rodou inteiro em 11 s.
- Instalação: `python -m pip install --use-deprecated=legacy-certs duckdb` (o truststore do pip falha nesta máquina com "check_hostname requires server_hostname").
