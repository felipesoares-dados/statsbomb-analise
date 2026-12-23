"""Comparador "o jogador está rendendo?": um jogador contra os pares da mesma posição, no mesmo campeonato e temporada.

Pergunta da aula:
  "Quero saber se o ponta titular está rendendo nos dados... preciso falar com o presidente até hoje à tarde."

Como responde:
  1. Posição principal de cada jogador na temporada = a que ele mais jogou em minutos (escalacoes_posicoes).
  2. Pares = mesmo grupo de posição, mesma competição e temporada, com pelo menos MIN_MINUTOS.
  3. Percentil de cada métrica por 90 minutos entre os pares (0 = pior, 100 = melhor; para faltas e perdas, invertido).
  4. Veredito = mediana dos percentis das métricas da posição: abaixo (< 35), no nível (35 a 65), acima (> 65).
  5. Página simples: veredito, 3 pontos fortes e 3 fracos; detalhes atrás de um botão (todas as métricas,
     tendência jogo a jogo, comportamento quando o time está perdendo).

Uso:
  python -X utf8 sb_05_comparar.py "Mbappé"                      (escolhe a temporada com mais minutos)
  python -X utf8 sb_05_comparar.py "Mbappé" 43 106               (competição e temporada da StatsBomb)
  python -X utf8 sb_05_comparar.py --listar "Copa do Mundo"      (lista competições/temporadas disponíveis)
Saída: relatorios/comparar_<jogador>_<comp>_<temp>.html
"""
import html
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

import sb_comum as sc

MIN_MINUTOS = 450
REL = sc.PROJETO / "relatorios"
GRUPO_POR_POSICAO = {1: "Goleiro", 2: "Lateral", 6: "Lateral", 7: "Lateral", 8: "Lateral",
                     3: "Zagueiro", 4: "Zagueiro", 5: "Zagueiro",
                     9: "Volante", 10: "Volante", 11: "Volante",
                     13: "Meia", 14: "Meia", 15: "Meia", 18: "Meia", 19: "Meia", 20: "Meia",
                     12: "Ponta", 16: "Ponta", 17: "Ponta", 21: "Ponta",
                     22: "Centroavante", 23: "Centroavante", 24: "Centroavante", 25: "Centroavante"}
# métricas que definem cada posição (por 90). As de "menos é melhor" ficam em INVERTIDAS.
METRICAS_POSICAO = {
    "Ponta": ["dribles_certos", "conducoes_progressivas", "entradas_area", "passes_para_chute", "xa", "xg", "gols",
              "grandes_chances_criadas", "cruzamentos", "pressoes", "recuperacoes"],
    "Centroavante": ["gols", "xg", "chutes", "grandes_chances", "entradas_area", "passes_para_chute", "xa",
                     "duelos_aereos_ganhos", "pressoes", "gols_decisivos"],
    "Meia": ["passes_progressivos_certos", "passes_para_chute", "xa", "passes_para_area", "conducoes_progressivas",
             "dribles_certos", "xg", "pre_assistencias", "pressoes", "recuperacoes"],
    "Volante": ["passes_certos", "passes_progressivos_certos", "passes_longos", "interceptacoes", "recuperacoes",
                "pressoes", "duelos_aereos_ganhos", "conducoes_progressivas"],
    "Lateral": ["cruzamentos", "passes_para_area", "passes_progressivos_certos", "conducoes_progressivas",
                "passes_para_chute", "xa", "interceptacoes", "recuperacoes", "pressoes", "duelos_aereos_ganhos"],
    "Zagueiro": ["interceptacoes", "recuperacoes", "duelos_aereos_ganhos", "passes_certos", "passes_progressivos_certos",
                 "passes_longos", "pressoes", "conducoes_progressivas"],
    "Goleiro": ["passes_certos", "passes_longos", "recuperacoes"],
}
INVERTIDAS = set()
NOMES = {"dribles_certos": "Dribles certos", "conducoes_progressivas": "Conduções progressivas", "entradas_area": "Entradas na área",
         "passes_para_chute": "Passes para chute", "xa": "xA do modelo (chance criada por passe)", "xg": "xG (gol esperado)", "gols": "Gols",
         "grandes_chances_criadas": "Grandes chances criadas", "cruzamentos": "Cruzamentos", "pressoes": "Pressões",
         "recuperacoes": "Recuperações de bola", "chutes": "Chutes", "grandes_chances": "Grandes chances (chutes xG ≥ 0,2)",
         "duelos_aereos_ganhos": "Duelos aéreos ganhos", "gols_decisivos": "Gols de empate ou desempate",
         "passes_progressivos_certos": "Passes progressivos certos", "passes_para_area": "Passes para a área",
         "pre_assistencias": "Pré-assistências", "passes_certos": "Passes certos", "passes_longos": "Passes longos",
         "interceptacoes": "Interceptações"}


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if unicodedata.category(c) != "Mn")


def minutos(t):
    if pd.isna(t):
        return np.nan
    m, s = str(t).split(":")
    return int(m) + int(s) / 60


def posicao_principal():
    p = pd.read_parquet(sc.LIMPOS / "escalacoes_posicoes.parquet")
    ini = p["from"].astype(object).map(minutos).astype(float)
    fim = p["to"].astype(object).map(minutos).astype(float)
    fim = fim.fillna(pd.Series(np.where(p["from_period"] >= 3, 120.0, 90.0), index=p.index))   # sem "to" = jogou até o fim
    p["min"] = (fim - ini).clip(lower=0)
    p["grupo"] = p["position_id"].map(GRUPO_POR_POSICAO)
    part = pd.read_parquet(sc.LIMPOS / "partidas.parquet", columns=["match_id", "competition_id", "season_id"])
    p = p.merge(part, on="match_id")
    g = p.groupby(["competition_id", "season_id", "player_id", "grupo"], observed=True)["min"].sum().reset_index()
    g = g.sort_values("min").drop_duplicates(["competition_id", "season_id", "player_id"], keep="last")
    pos = p.groupby(["competition_id", "season_id", "player_id", "position"], observed=True)["min"].sum().reset_index()
    pos = pos.sort_values("min").drop_duplicates(["competition_id", "season_id", "player_id"], keep="last")
    return g.drop(columns="min").merge(pos.drop(columns="min"), on=["competition_id", "season_id", "player_id"])


def carregar():
    t = pd.read_parquet(sc.CONSUMO / "jogador_temporada.parquet")
    if "xa_modelo" in t.columns:                       # xA do modelo quando existe; senão o xG do chute gerado
        t["xa"], t["xa_p90"] = t["xa_modelo"], t["xa_modelo_p90"]
    else:
        t["xa"], t["xa_p90"] = t["xa_chute"], t["xa_chute_p90"]
    t = t.merge(posicao_principal(), on=["competition_id", "season_id", "player_id"], how="left")
    t["player_name"], t["player_nickname"] = t.player_name.astype(str), t.player_nickname.astype(object).where(t.player_nickname.notna(), None)
    c = pd.read_parquet(sc.LIMPOS / "competicoes.parquet", columns=["competition_id", "season_id", "competition_name", "season_name"])
    return t.merge(c, on=["competition_id", "season_id"], how="left")


def percentil(pares, valor, invertida=False):
    v = pares.dropna()
    if not len(v) or pd.isna(valor):
        return np.nan
    abaixo, igual = (v < valor).mean(), (v == valor).mean()
    p = 100 * (abaixo + igual / 2)
    return 100 - p if invertida else p


def escolher(t, nome, comp=None, temp=None):
    alvo = norm(nome)
    m = t[t.player_name.map(norm).str.contains(alvo, regex=False) | t.player_nickname.astype(str).replace("nan", "").map(norm).str.contains(alvo, regex=False)]
    if comp is not None:
        m = m[(m.competition_id == comp) & (m.season_id == temp)]
    if m.empty:
        sys.exit(f"Nenhum jogador com '{nome}'" + (f" em {comp}/{temp}" if comp is not None else ""))
    if m.player_id.nunique() > 1:
        print("Mais de um jogador encontrado; usando o de mais minutos:")
        print(m.groupby(["player_id", "player_name"], observed=True).minutos.sum().sort_values(ascending=False).head(8).to_string())
    return m.sort_values("minutos").iloc[-1]


def comparar(t, j):
    grupo = j.grupo if isinstance(j.grupo, str) else "Meia"
    camp = t[(t.competition_id == j.competition_id) & (t.season_id == j.season_id)]
    # torneio curto (Copa, Euro): 450 minutos é quase o torneio inteiro; usa 40% do máximo jogado no torneio
    minimo = min(MIN_MINUTOS, 0.4 * camp.minutos.max())
    pares = camp[(camp.grupo == grupo) & (camp.minutos >= minimo) & (camp.player_id != j.player_id)]
    linhas = []
    for m in METRICAS_POSICAO[grupo]:
        col = f"{m}_p90"
        if col not in t.columns:
            continue
        linhas.append({"metrica": m, "nome": NOMES.get(m, m), "valor_p90": j[col], "mediana_pares": pares[col].median(),
                       "percentil": percentil(pares[col], j[col], m in INVERTIDAS)})
    r = pd.DataFrame(linhas)
    if "pct_duelos_aereos_ganhos" in t.columns and grupo in ("Centroavante", "Zagueiro", "Volante", "Lateral"):
        r.loc[len(r)] = {"metrica": "pct_duelos_aereos_ganhos", "nome": "% de duelos aéreos ganhos",
                         "valor_p90": j.pct_duelos_aereos_ganhos, "mediana_pares": pares.pct_duelos_aereos_ganhos.median(),
                         "percentil": percentil(pares.pct_duelos_aereos_ganhos, j.pct_duelos_aereos_ganhos)}
    r.attrs["minimo"] = minimo
    return grupo, pares, r


def veredito(r):
    med = r.percentil.median()
    if med < 35:
        return med, "abaixo do nível dos pares", "#b3261e"
    if med > 65:
        return med, "acima do nível dos pares", "#1b7f3b"
    return med, "no nível dos pares", "#5f6368"


def tendencia(j):
    jp = pd.read_parquet(sc.CONSUMO / "jogador_partida.parquet")
    jp = jp[(jp.player_id == j.player_id) & (jp.competition_id == j.competition_id) & (jp.season_id == j.season_id) & (jp.minutos > 0)]
    datas = pd.read_parquet(sc.LIMPOS / "partidas.parquet", columns=["match_id", "match_date", "home_team_name", "away_team_name"])
    return jp.merge(datas, on="match_id").sort_values("match_date")


def svg_tendencia(jp, metricas, largura=760, altura=220):
    """Linha por jogo da soma das métricas da posição por 90, média móvel de 3 jogos. Uma série: sem legenda."""
    if len(jp) < 3:
        return "<p>Menos de 3 jogos: sem tendência.</p>"
    cols = [m for m in metricas if m in jp.columns and m not in ("xa",)]
    serie = (jp[cols].sum(axis=1) / jp.minutos * 90).rolling(3, min_periods=1).mean().to_numpy()
    n, mx = len(serie), max(serie.max(), 1e-9)
    x = lambda i: 40 + i * (largura - 60) / max(n - 1, 1)
    y = lambda v: altura - 30 - v / mx * (altura - 50)
    pontos = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(serie))
    marcas = "".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="4" fill="#1a73e8" stroke="#fff" stroke-width="2">'
                     f'<title>{html.escape(str(d)[:10])} {html.escape(str(a))} x {html.escape(str(b))}: {v:.1f}</title></circle>'
                     for i, (v, d, a, b) in enumerate(zip(serie, jp.match_date, jp.home_team_name, jp.away_team_name)))
    return (f'<svg viewBox="0 0 {largura} {altura}" width="100%" role="img" aria-label="Tendência jogo a jogo">'
            f'<line x1="40" y1="{altura-30}" x2="{largura-20}" y2="{altura-30}" stroke="#dadce0"/>'
            f'<polyline points="{pontos}" fill="none" stroke="#1a73e8" stroke-width="2"/>{marcas}'
            f'<text x="40" y="{altura-10}" font-size="12" fill="#5f6368">1º jogo</text>'
            f'<text x="{largura-20}" y="{altura-10}" font-size="12" fill="#5f6368" text-anchor="end">último jogo</text></svg>')


def barras(r):
    linhas = []
    for _, l in r.sort_values("percentil", ascending=False).iterrows():
        p = 0 if pd.isna(l.percentil) else l.percentil
        linhas.append(f'<tr><td>{html.escape(l.nome)}</td><td class="n">{l.valor_p90:.2f}</td><td class="n">{l.mediana_pares:.2f}</td>'
                      f'<td><div class="trilho"><div class="barra" style="width:{p:.0f}%"></div><div class="meio"></div></div></td>'
                      f'<td class="n">{p:.0f}</td></tr>')
    return ("<table><tr><th>Métrica (por 90)</th><th>Jogador</th><th>Mediana dos pares</th><th>Percentil entre os pares</th><th></th></tr>"
            + "".join(linhas) + "</table><p class='nota'>Percentil: 0 = pior, 50 = mediana (linha cinza), 100 = melhor entre os pares. "
            "Duelos aéreos em %: taxa da temporada, não por 90.</p>")


def game_state(j):
    f = sc.CONSUMO / "jogador_muda_quando_perde.parquet"
    if not f.exists():
        return ""
    g = pd.read_parquet(f)
    g = g[(g.player_id == j.player_id) & (g.competition_id == j.competition_id) & (g.season_id == j.season_id)]
    if g.empty:
        return "<p>Minutos insuficientes perdendo e não perdendo para comparar.</p>"
    cols = [c for c in g.columns if c.endswith("_p90_perdendo")][:8]
    linhas = "".join(f"<tr><td>{NOMES.get(c.replace('_p90_perdendo',''), c.replace('_p90_perdendo',''))}</td>"
                     f"<td class='n'>{g[c].iloc[0]:.2f}</td><td class='n'>{g[c.replace('perdendo','nao_perdendo')].iloc[0]:.2f}</td></tr>"
                     for c in cols if pd.notna(g[c].iloc[0]))
    return ("<table><tr><th>Métrica (por 90)</th><th>Time perdendo</th><th>Empatando ou ganhando</th></tr>" + linhas + "</table>")


AVISO_DEFESA = ("<p class='nota' style='background:#fef7e0;padding:10px 14px;border-radius:12px'>Atenção: dados de evento só registram "
                "ações com bola. Boa parte do trabalho do zagueiro é sem bola (posicionamento, fechar espaço, impedir a bola nas costas) "
                "e não aparece aqui. Um zagueiro com muitas ações pode estar sendo mais exigido, não sendo melhor. Confirmar no vídeo.</p>")


def pagina(j, grupo, pares, r):
    med, texto, cor = veredito(r)
    ok = r.dropna(subset=["percentil"])
    fortes = ok.nlargest(3, "percentil")
    fracos = ok.nsmallest(3, "percentil")
    item = lambda l: f"<li>{html.escape(l.nome)}: percentil {l.percentil:.0f} ({l.valor_p90:.2f} por 90; pares {l.mediana_pares:.2f})</li>"
    jp = tendencia(j)
    nome = j.player_nickname if isinstance(j.player_nickname, str) and j.player_nickname else j.player_name
    camp = f"{j.competition_name} {j.season_name}"
    return f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8"><title>{html.escape(nome)}: está rendendo?</title>
<style>body{{font-family:system-ui,Segoe UI,sans-serif;max-width:860px;margin:32px auto;padding:0 16px;color:#202124}}
.v{{font-size:28px;font-weight:700;color:{cor}}} .sub{{color:#5f6368}} ul{{line-height:1.7}}
table{{border-collapse:collapse;width:100%;margin:12px 0}} td,th{{padding:6px 8px;border-bottom:1px solid #eee;text-align:left;font-size:14px}}
.n{{text-align:right;font-variant-numeric:tabular-nums}} .trilho{{position:relative;background:#f1f3f4;height:10px;border-radius:4px;width:220px}}
.barra{{background:#1a73e8;height:10px;border-radius:4px}} .meio{{position:absolute;left:50%;top:-3px;width:2px;height:16px;background:#9aa0a6}}
details{{margin-top:24px}} summary{{cursor:pointer;font-weight:600;background:#e8f0fe;padding:10px 14px;border-radius:12px}}
.nota{{color:#5f6368;font-size:13px}}</style></head><body>
<p class="sub">{html.escape(camp)} · {html.escape(grupo)} ({html.escape(str(j.position))}) · {j.minutos:.0f} minutos em {int(j.partidas)} jogos</p>
<h1>{html.escape(nome)}</h1>
<p class="v">Está {texto}</p>
<p class="sub">Percentil mediano {med:.0f} nas {len(ok)} métricas da posição, contra {len(pares)} {html.escape(grupo.lower())}s
do mesmo campeonato com {r.attrs.get("minimo", MIN_MINUTOS):.0f}+ minutos.</p>
{"<p class='nota' style='background:#fef7e0;padding:10px 14px;border-radius:12px'>Poucos pares (menos de 10): o percentil fica grosseiro. Ler como indicação, não como veredito.</p>" if len(pares) < 10 else ""}
{"<p class='nota' style='background:#fef7e0;padding:10px 14px;border-radius:12px'>O jogador tem poucos minutos nesta competição: os números por 90 ainda oscilam muito.</p>" if j.minutos < r.attrs.get("minimo", MIN_MINUTOS) else ""}
{AVISO_DEFESA if grupo in ("Zagueiro", "Goleiro", "Volante") else ""}
<h3>Onde mais se destaca</h3><ul>{"".join(item(l) for _, l in fortes.iterrows())}</ul>
<h3>Onde fica abaixo</h3><ul>{"".join(item(l) for _, l in fracos.iterrows())}</ul>
<details><summary>Ver todas as métricas</summary>{barras(r)}</details>
<details><summary>Ver a tendência jogo a jogo</summary><p class="nota">Soma das ações da posição por 90 minutos, média dos últimos 3 jogos.</p>{svg_tendencia(jp, METRICAS_POSICAO[grupo])}</details>
<details><summary>Ver como joga quando o time está perdendo</summary>{game_state(j)}</details>
<p class="nota">Dados: StatsBomb Open Data. Métricas por 90 minutos com os minutos reais da escalação.</p>
</body></html>"""


def main():
    a = sys.argv[1:]
    t = carregar()
    if a and a[0] == "--listar":
        c = t.drop_duplicates(["competition_id", "season_id"])[["competition_id", "season_id", "competition_name", "season_name"]]
        if len(a) > 1:
            c = c[c.competition_name.map(norm).str.contains(norm(a[1]))]
        print(c.sort_values(["competition_name", "season_name"]).to_string(index=False))
        return
    nome = a[0] if a else "Mbappé"
    comp, temp = (int(a[1]), int(a[2])) if len(a) >= 3 else (None, None)
    j = escolher(t, nome, comp, temp)
    grupo, pares, r = comparar(t, j)
    med, texto, _ = veredito(r)
    REL.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", norm(j.player_name)).strip("_")
    saida = REL / f"comparar_{slug}_{int(j.competition_id)}_{int(j.season_id)}.html"
    saida.write_text(pagina(j, grupo, pares, r), encoding="utf-8")
    print(f"{j.player_name} | {j.competition_name} {j.season_name} | {grupo} | {j.minutos:.0f} min | pares: {len(pares)}")
    print(f"Veredito: {texto} (percentil mediano {med:.0f})")
    print(r.round(2).to_string(index=False))
    print("página:", saida)


if __name__ == "__main__":
    main()
