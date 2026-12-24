r"""Apresentação da Copa de 2022, a partir de painel_copa/dados.json, no visual dos slides do Cruzeiro.
Uso: E:\Anaconda\python.exe -X utf8 scripts\copa_slides.py     -> relatorios/slides/Copa_2022_como_a_Argentina_foi_campea.pdf
Depois, com o python do sistema: python scripts\copa_slides_pagina.py     (faz o PDF abrir uma página por vez)"""
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Rectangle

R = Path(__file__).resolve().parents[1]; SAIDA = R / "relatorios" / "slides"
CELESTE, AZUL, DOURADO, CINZA, TXT, FRACO = "#8ec3ea", "#1f5fbf", "#f6b40e", "#a3abb6", "#1b2430", "#5f6b7a"
plt.rcParams.update({"font.family": "Arial", "text.parse_math": False, "text.color": TXT})
LARANJA = "#e8710a"
bruto = (R / "painel_copa" / "dados.json").read_text(encoding="utf-8").replace("Enzo Fernandez", "Enzo Fernández").replace("Alexis MacAllister", "Alexis Mac Allister")
D = json.loads(bruto); T = D["tm"]; ARG = next(x for x in D["sel"] if x["n"] == "Argentina")
br = lambda v, c=1: f"{v:.{c}f}".replace(".", ",")


def folha(titulo: str, sub: str, texto: str, nota: str) -> plt.Figure:
    fig = plt.figure(figsize=(16, 9), facecolor="white"); fig.add_artist(Rectangle((0, 0.978), 1, 0.022, color=CELESTE, transform=fig.transFigure))
    fig.text(0.04, 0.945, titulo, fontsize=25, fontweight="bold", va="top"); fig.text(0.04, 0.885, sub, fontsize=13, color=FRACO, va="top")
    fig.add_artist(Rectangle((0.04, 0.055), 0.92, 0.09, color="#eef6fc", transform=fig.transFigure)); fig.text(0.055, 0.1, texto, fontsize=13.5, va="center", linespacing=1.6)
    fig.text(0.04, 0.02, nota, fontsize=9.5, color=FRACO); im = plt.imread(R / "referencias/imagens/statsbomb_logo_capa.png")
    ax = fig.add_axes([0.84, 0.895, 0.12, 0.05]); ax.imshow(im); ax.axis("off"); ax.set_anchor("E")
    return fig


def posicao(i: int) -> str:
    v = ARG["v"][i]; a, b = (1 + sum(x["v"][i] > v + 1e-9 for x in D["sel"]), 1 + sum(x["v"][i] < v - 1e-9 for x in D["sel"]))
    return f"{a}ª que mais" if a <= b else f"{b}ª que menos"


def jeito() -> plt.Figure:
    fig = folha("Argentina campeã de 2022: paciência com a bola e segurança na defesa", "Cada bolinha cinza é uma das outras 31 seleções da Copa. A azul grande é a Argentina.",
                "Em resumo: a Argentina ficou muito com a bola, criou chances boas e quase não deixou o rival finalizar. Quando perdia a bola, apertava na hora.\n"
                "Ela teve cinco pênaltis durante os jogos. Sem contar pênaltis de ninguém, passa de 3ª para 6ª em gols esperados e continua a 2ª que menos cedeu.",
                "Gols esperados: soma da chance de gol de cada finalização. Médias por jogo, sem a disputa de pênaltis. Fonte: StatsBomb Open Data.")
    L = [(0, "Minutos com a bola", "por jogo"), (4, "Finalizações", "por jogo"), (5, "Gols esperados", "por jogo"), (13, "Pressões logo depois de perder a bola", "por jogo"),
         (8, "Finalizações sofridas", "por jogo; mais à direita, sofreu menos"), (9, "Gols esperados sofridos", "por jogo; mais à direita, sofreu menos")]
    for x, t, ha in ((0.70, "Argentina", "center"), (0.785, "Média das 32", "center"), (0.96, "Posição da Argentina", "right")):
        fig.text(x, 0.815, t, fontsize=12.5, color=FRACO, ha=ha)
    for k, (i, nome, un) in enumerate(L):
        y = 0.75 - k * 0.103; v = np.array([x["v"][i] for x in D["sel"]]); a = ARG["v"][i]; q = (v - v.min()) / np.ptp(v); p = (a - v.min()) / np.ptp(v)
        if T[i][3] < 0: q, p = 1 - q, 1 - p
        fig.text(0.04, y + 0.012, nome, fontsize=15, fontweight="bold", va="center"); fig.text(0.04, y - 0.022, un, fontsize=11.5, color=FRACO, va="center")
        ax = fig.add_axes([0.33, y - 0.035, 0.31, 0.07]); ax.axhline(0, color="#dfe4ea", lw=2, zorder=0); ax.scatter(q, np.zeros(32), s=70, color="#8a93a0", alpha=0.45, lw=0)
        ax.scatter([p], [0], s=300, color=AZUL, edgecolor="white", lw=2.5, zorder=3); ax.set_xlim(-0.04, 1.04); ax.set_ylim(-1, 1); ax.axis("off")
        c = T[i][2]; fig.text(0.70, y, br(a, c), fontsize=20, fontweight="bold", ha="center", va="center"); fig.text(0.785, y, br(v.mean(), c), fontsize=15, color=FRACO, ha="center", va="center")
        fig.text(0.96, y, posicao(i), fontsize=17, fontweight="bold", color=AZUL, ha="right", va="center")
        if k < 5: fig.add_artist(plt.Line2D([0.04, 0.96], [y - 0.0515] * 2, color="#dfe4ea", lw=1))
    return fig


def campo(ax):
    k = dict(color="#9aa5b3", lw=1.4, zorder=1, fill=False)
    for x, y, w, h in ((0, 0, 80, 60), (18, 0, 44, 18), (30, 0, 20, 6), (36, -1.8, 8, 1.8)): ax.add_patch(Rectangle((x, y), w, h, **k))
    ax.add_patch(Arc((40, 12), 20, 20, theta1=37, theta2=143, color="#9aa5b3", lw=1.4)); ax.add_patch(Arc((40, 60), 20, 20, theta1=180, theta2=360, color="#9aa5b3", lw=1.4))
    ax.set_xlim(-1, 81); ax.set_ylim(61, -3); ax.set_aspect("equal"); ax.axis("off")


def finalizacoes() -> plt.Figure:
    f, s = ARG["ch"], ARG["so"]; n = len(ARG["j"]); g = lambda q: sum(p[3] == 2 for p in q)
    fig = folha(f"A Argentina finalizou {len(f)} vezes e deixou os rivais finalizarem {len(s)}", f"As finalizações dos {n} jogos, sem contar pênaltis. O gol está no alto de cada campo.",
                f"Em resumo: para cada finalização que cedeu, a Argentina deu mais de duas. Foram {br(len(f) / n)} por jogo contra {br(len(s) / n)} dos rivais.\n"
                f"Quase dois terços das finalizações dela saíram de dentro da área ({sum(p[0] >= 102 and 18 <= p[1] <= 62 for p in f)} de {len(f)}). Só a Croácia finalizou mais que ela em um jogo, e perdeu por 3 a 0.",
                "Bolinha maior quer dizer mais chance de gol. Fonte: StatsBomb Open Data.")
    for x, q, t in ((0.04, f, "A Argentina finalizando"), (0.52, s, "Os rivais finalizando")):
        fig.text(x, 0.815, t, fontsize=16, fontweight="bold"); fig.text(x, 0.783, f"{len(q)} finalizações, {g(q)} gols, {br(sum(p[2] for p in q))} gols esperados", fontsize=12.5, color=FRACO)
        ax = fig.add_axes([x, 0.2, 0.44, 0.565]); campo(ax)
        for r, cor in ((0, CINZA), (1, AZUL), (2, DOURADO)):
            m = [p for p in q if p[3] == r and p[0] >= 60]; ax.scatter([p[1] for p in m], [120 - p[0] for p in m], s=[45 + 750 * p[2] for p in m], color=cor, alpha=1 if r == 2 else 0.75, edgecolor="#6b4b00" if r == 2 else "white", lw=0.9, zorder=2 + r)
    for x, cor, t in ((0.355, DOURADO, "Gol"), (0.42, AZUL, "No gol, sem entrar"), (0.555, CINZA, "Errada ou bloqueada")):
        fig.add_artist(plt.Line2D([x], [0.172], marker="o", ms=11, color=cor, ls="")); fig.text(x + 0.011, 0.172, t, fontsize=12.5, va="center")
    return fig



def faixa(fig, y: float, i: int, nome: str, un: str, x0: float = 0.04, xf: tuple = (0.04, 0.4), xv: float = 0.44) -> None:
    """Uma estatística: nome, posição, as 32 seleções numa linha e o valor da Argentina."""
    v = np.array([x["v"][i] for x in D["sel"]]); a = ARG["v"][i]; q, p = (v - v.min()) / np.ptp(v), (a - v.min()) / np.ptp(v)
    if T[i][3] < 0: q, p = 1 - q, 1 - p
    fig.text(x0, y + 0.045, nome, fontsize=14.5, fontweight="bold", va="center"); fig.text(xv, y + 0.045, posicao(i), fontsize=14.5, fontweight="bold", color=AZUL, va="center", ha="right")
    ax = fig.add_axes([x0 - 0.008, y - 0.012, xv - x0 + 0.016, 0.045]); ax.axhline(0, color="#dfe4ea", lw=2, zorder=0); ax.scatter(q, np.zeros(32), s=60, color="#8a93a0", alpha=0.45, lw=0)
    ax.scatter([p], [0], s=260, color=AZUL, edgecolor="white", lw=2.5, zorder=3); ax.set_xlim(-0.03, 1.03); ax.set_ylim(-1, 1); ax.axis("off")
    c, pc = T[i][2], "%" if T[i][4] else ""; fig.text(x0, y - 0.026, f"{br(a, c)}{pc} {un}. Média das 32: {br(v.mean(), c)}{pc}", fontsize=12, color=FRACO, va="center")


def inteiro(ax) -> None:
    k = dict(color="#8b96a5", lw=1.3, zorder=3, fill=False)
    for x, y, w, h in ((0, 0, 80, 120), (18, 0, 44, 18), (30, 0, 20, 6), (18, 102, 44, 18), (30, 114, 20, 6), (36, -1.8, 8, 1.8), (36, 120, 8, 1.8)): ax.add_patch(Rectangle((x, y), w, h, **k))
    ax.plot([0, 80], [60, 60], color="#8b96a5", lw=1.3, zorder=3); ax.add_patch(Arc((40, 60), 20, 20, color="#8b96a5", lw=1.3, zorder=3))
    ax.set_xlim(-1, 81); ax.set_ylim(122.5, -2.5); ax.set_aspect("equal"); ax.axis("off")


def capa() -> plt.Figure:
    fig = plt.figure(figsize=(16, 9), facecolor="white"); fig.add_artist(Rectangle((0, 0.56), 1, 0.44, color=CELESTE, transform=fig.transFigure)); esc = "#0c2f57"
    fig.text(0.06, 0.88, "Como a Argentina foi campeã", fontsize=42, fontweight="bold", color=esc, va="top")
    fig.text(0.06, 0.755, "A Copa do Mundo de 2022 em números:\no jeito de jogar da campeã contra as outras 31 seleções", fontsize=19, color=esc, va="top", linespacing=1.5)
    j = ARG["j"]; gp, gc = sum(x["g"] for x in j), sum(x["c"] for x in j)
    for k, (a, b, c) in enumerate([(f"{len(j)}", "jogos", "uma derrota, na estreia"), (f"{gp} a {gc}", "em gols", "sem as disputas de pênaltis"), ("2ª", "que menos deixou finalizar", f"{br(ARG['v'][8])} finalizações sofridas por jogo"), ("2ª", "que mais ficou com a bola", f"{br(ARG['v'][0])} minutos por jogo")]):
        x = 0.06 + k * 0.232; fig.text(x, 0.42, a, fontsize=36, fontweight="bold", color=AZUL, va="center"); fig.text(x, 0.345, b, fontsize=15, fontweight="bold", va="center"); fig.text(x, 0.305, c, fontsize=12, color=FRACO, va="center")
    fig.text(0.06, 0.12, "Felipe Soares", fontsize=15, fontweight="bold", va="center"); fig.text(0.06, 0.082, "Estudo de ciência de dados aplicada ao futebol | dezembro de 2026 | github.com/felipesoares-dados/statsbomb-analise", fontsize=12, color=FRACO, va="center")
    fig.text(0.06, 0.035, "Fonte: StatsBomb Open Data.", fontsize=10.5, color=FRACO, va="center"); ax = fig.add_axes([0.76, 0.085, 0.18, 0.07]); ax.imshow(plt.imread(R / "referencias/imagens/statsbomb_logo_capa.png")); ax.axis("off"); ax.set_anchor("E")
    return fig


def caminho() -> plt.Figure:
    J = ARG["j"]; assert all(j["x"][0] > j["x"][1] for j in J) and [j["v"] for j in J if j["n"][0] < j["n"][1]] == ["Croácia"]
    fig = folha("A Argentina criou mais que o rival nos sete jogos, até no que perdeu", "O número da Argentina vem sempre primeiro.",
                "Em resumo: a estreia foi a única derrota, e mesmo nela a Argentina criou bem mais que a Arábia Saudita.\nO jogo mais apertado em chances foi contra o México, quando ela menos criou. Na final, a França foi quem mais criou contra ela.",
                "Gols esperados: soma da chance de gol de cada finalização, com os pênaltis marcados durante os jogos. Sem as disputas de pênaltis. Fonte: StatsBomb Open Data.")
    for x, t, ha in ((0.04, "Jogo", "left"), (0.31, "Placar", "center"), (0.47, "Finalizações", "center"), (0.56, "Gols esperados", "left")): fig.text(x, 0.815, t, fontsize=12.5, color=FRACO, ha=ha)
    for x, cor, t in ((0.80, AZUL, "Argentina"), (0.89, CINZA, "Rival")): fig.add_artist(Rectangle((x, 0.812), 0.011, 0.018, color=cor, transform=fig.transFigure)); fig.text(x + 0.016, 0.821, t, fontsize=12.5, va="center")
    for k, j in enumerate(J):
        y = 0.762 - k * 0.0885; fig.text(0.04, y + 0.012, j["v"], fontsize=16, fontweight="bold", va="center"); fig.text(0.04, y - 0.02, j["f"], fontsize=11.5, color=FRACO, va="center")
        fig.text(0.31, y + (0.012 if j["pe"] else 0), f"{j['g']} x {j['c']}", fontsize=19, fontweight="bold", ha="center", va="center")
        if j["pe"]: fig.text(0.31, y - 0.021, f"{j['pe'][0]} x {j['pe'][1]} nos pênaltis", fontsize=11.5, color=FRACO, ha="center", va="center")
        fig.text(0.47, y, f"{j['n'][0]} x {j['n'][1]}", fontsize=16, ha="center", va="center")
        for q, (v, cor) in enumerate(zip(j["x"], (AZUL, CINZA))):
            w = 0.34 * v / 3.2; yy = y + 0.004 - q * 0.027; fig.add_artist(Rectangle((0.56, yy), w, 0.022, color=cor, transform=fig.transFigure)); fig.text(0.56 + w + 0.007, yy + 0.011, br(v), fontsize=12.5, va="center", fontweight="normal" if q else "bold")
        if k < 6: fig.add_artist(plt.Line2D([0.04, 0.96], [y - 0.0445] * 2, color="#dfe4ea", lw=1))
    return fig


def reacao() -> plt.Figure:
    z = ARG["pr"]; n = sum(z); lados = sum(v for k, v in enumerate(z) if k % 3 != 1); assert ARG["v"][13] == sorted((x["v"][13] for x in D["sel"]), reverse=True)[2]
    fig = folha("Quando perde a bola, a Argentina aperta na hora", "Cada bolinha cinza é uma das outras 31 seleções da Copa. A azul grande é a Argentina.",
                f"Em resumo: ela não pressiona a saída do rival o jogo todo. O forte é a reação logo depois de perder a bola, que quase nunca virou finalização do rival.\nA pressão acontece mais pelos lados: {100 * lados / n:.0f}% das {n} pressões foram ali, e {100 - 100 * lados / n:.0f}%, no meio.",
                "Pressão: um jogador aperta o rival que está com a bola. Fonte: StatsBomb Open Data.")
    for k, a in enumerate([(13, "Pressões logo depois de perder a bola", "por jogo"), (12, "Pressões no jogo todo", "por jogo"), (14, "Pressões perto do gol do rival", "do total"), (10, "Perdas que viram finalização do rival", "em até 15 s; mais à direita, menos")]): faixa(fig, 0.735 - k * 0.15, *a, xv=0.50)
    fig.text(0.60, 0.815, "Onde a Argentina pressiona", fontsize=16, fontweight="bold"); fig.text(0.60, 0.783, "quanto do total em cada parte do campo; ela ataca para cima", fontsize=12.5, color=FRACO)
    ax = fig.add_axes([0.60, 0.165, 0.30, 0.60]); cm = LinearSegmentedColormap.from_list("c", ["#f3f8fd", "#2b6cb0"]); mx = max(z)
    for k, v in enumerate(z):
        x, y = (k % 3) * 80 / 3, (5 - k // 3) * 20; ax.add_patch(Rectangle((x, y), 80 / 3, 20, color=cm(v / mx), ec="white", lw=2)); ax.text(x + 40 / 3, y + 10, f"{100 * v / n:.0f}%", ha="center", va="center", fontsize=14, color="white" if v / mx > 0.75 else TXT, zorder=4)
    inteiro(ax); return fig


def espaco() -> plt.Figure:
    fig = folha("Onde a campeã teve espaço e onde deu espaço", "Compara com a média da Copa, em cada ponto do campo, quem chegaria primeiro na bola. Nos dois campos, a Argentina ataca para cima.",
                "Em resumo: com a bola, a Argentina teve mais espaço para sair jogando do que para chegar à área do rival.\nSem a bola, deu menos espaço que a média justamente onde é mais perigoso: perto da própria área.",
                "Conta feita com 49 mil imagens da posição dos jogadores na hora do passe. Elas não trazem velocidade nem direção da corrida: o cálculo considera todos parados. Fonte: StatsBomb Open Data.")
    cm = LinearSegmentedColormap.from_list("d", [LARANJA, "#f4f5f7", AZUL]); ger = np.array([np.nan if v is None else v for v in ARG["e"]["gerou"]], float).reshape(18, 12); deu = -np.array([np.nan if v is None else v for v in ARG["e"]["deu"]], float)[::-1].reshape(18, 12)
    for x, g, t, a, b, onde in ((0.055, ger, "Quando a Argentina\ntinha a bola", "Teve mais espaço que a média", "Teve menos espaço que a média", ["Mais espaço no próprio campo, sobretudo pela esquerda.", "Menos espaço perto da área do rival e do meio para a direita."]),
                              (0.535, deu, "Quando o rival\ntinha a bola", "Deu menos espaço que a média", "Deu mais espaço que a média", ["Menos espaço perto da própria área, principalmente pelos lados.", "Mais espaço no campo do rival, do lado esquerdo do desenho."])):
        fig.text(x + 0.23, 0.825, t, fontsize=16, fontweight="bold", va="top", linespacing=1.3); ax = fig.add_axes([x - 0.03, 0.17, 0.27, 0.665]); ax.imshow(g[::-1], extent=(0, 80, 120, 0), cmap=cm, vmin=-9, vmax=9, zorder=0, interpolation="nearest"); inteiro(ax)
        for k, (cor, r) in enumerate(((AZUL, a), (LARANJA, b))): fig.add_artist(Rectangle((x + 0.23, 0.70 - k * 0.04), 0.013, 0.021, color=cor, transform=fig.transFigure)); fig.text(x + 0.25, 0.7105 - k * 0.04, r, fontsize=12.5, va="center")
        for k, l in enumerate(onde): fig.text(x + 0.23, 0.57 - k * 0.14, "\n".join(textwrap.wrap(l, 27)), fontsize=14, va="top", linespacing=1.45)
        fig.text(x + 0.23, 0.225, "Cor mais forte: diferença de\n9 pontos em 100, ou mais", fontsize=11, color=FRACO, linespacing=1.4)
    return fig


def ritmo() -> plt.Figure:
    L = sorted((x for x in D["jog"] if x["t"] == "Argentina" and x["r"]), key=lambda x: -x["m"]); H = ["Jogadas com a bola", "Passes", "Pressões", "Segundos com a bola"]
    mais = lambda k: max(L, key=lambda x: x["r"][k][0])["n"]; assert (mais(0), mais(1), mais(2), min(L, key=lambda x: x["r"][3][0])["n"]) == ("Rodrigo De Paul", "Rodrigo De Paul", "Julián Álvarez", "Lautaro Martínez")
    fig = folha("De Paul foi o motor, e Julián Álvarez, quem mais pressionou", "Cada jogador comparado com a média da própria Argentina, a cada 90 minutos. Azul é acima da média do time; cinza, abaixo.",
                "Em resumo: ninguém participou tanto quanto De Paul. Álvarez tocou pouco na bola, mas pressionou quase o dobro da média do time.\nDi María foi quem mais segurou a bola, e Lautaro, quem soltou mais rápido. Messi participou mais que a média e pressionou perto dela.",
                "Quem jogou 270 minutos ou mais, sem o goleiro. Segundos com a bola: tempo entre dominar e soltar; número baixo quer dizer que joga mais rápido. Fonte: StatsBomb Open Data.")
    X, w = [0.30, 0.468, 0.636, 0.804], 0.156; h = 0.0443; az = LinearSegmentedColormap.from_list("a", ["#ffffff", "#4a90cf"]); cz = LinearSegmentedColormap.from_list("b", ["#ffffff", "#a3abb6"])
    for k, x in enumerate(X): fig.text(x + w / 2, 0.828, H[k], fontsize=13.5, fontweight="bold", ha="center"); fig.text(x + w / 2, 0.803, f"média do time: {br(L[0]['r'][k][1], 1 if k > 2 else 0)}", fontsize=11.5, color=FRACO, ha="center")
    for i, p in enumerate(L):
        y = 0.747 - i * (h + 0.0028); fig.text(0.04, y + h / 2, p["n"], fontsize=14, fontweight="bold", va="center"); fig.text(0.285, y + h / 2, f"{p['m']} min", fontsize=11.5, color=FRACO, va="center", ha="right")
        for k, x in enumerate(X):
            v, m = p["r"][k]; q = (v / m - 1) / 0.55; fig.add_artist(Rectangle((x, y), w, h, color=az(min(1, q) * 0.85) if q >= 0 else cz(min(1, -q) * 0.85), transform=fig.transFigure)); fig.text(x + w / 2, y + h / 2, br(v, 1 if k > 2 else 0), fontsize=14, ha="center", va="center")
    return fig


NOMES = ["Gols esperados", "Gols sem pênalti", "Finalizações", "Duelos de\ndefesa ganhos", "Interceptações", "Duelos aéreos\nganhos", "Cortes na\nprópria área", "Foi driblado\n(menos é melhor)", "Assistências\nesperadas", "Passes para\nfinalização", "Passes para\na área", "Dribles certos",
         "Pressões", "Pressões ao\nperder a bola", "Pressões\nno ataque", "Passes que\navançam", "Conduções que\navançam", "Passes certos", "% de passes certos\nsob pressão"]


def jogadores() -> plt.Figure:
    a, b = (next(x for x in D["comp"] if x["n"] == n) for n in ("Lionel Messi", "Kylian Mbappé")); d = [p - q for p, q in zip(a["p"], b["p"])]; va, vb = sum(x >= 10 for x in d), sum(x <= -10 for x in d); n = len(d)
    ga, gb = (next(x["v"] for x in D["jog"] if x["i"] == q["i"]) for q in (a, b)); top = D["top"][:10]; assert [x["n"] for x in top[:2]] == ["Ángel Di María", "Lionel Messi"]
    fig = folha("Messi x Mbappé, e os dez melhores do meio para a frente", f"Messi: {a['m']} minutos, {ga[1]} gols e {ga[3]} assistências. Mbappé: {b['m']} minutos, {gb[1]} gols e {gb[3]} assistências.",
                f"Em resumo: Messi vai melhor em {va} das {n} estatísticas, e Mbappé, em {vb}; nas outras {n - va - vb}, são parecidos. Messi cria e constrói mais; Mbappé finaliza e marca mais.\nNa nota geral, os dois primeiros são da campeã. Di María lidera com só {top[0]['m']} minutos: menos jogos deixam o número menos firme.",
                "Os dois são medidos contra a posição que mais ocuparam: Messi, centroavantes; Mbappé, pontas. Só quem jogou 270 minutos ou mais. Mostra como foi a Copa, não a carreira. Fonte: StatsBomb Open Data.")
    fig.text(0.04, 0.825, "Messi x Mbappé", fontsize=16, fontweight="bold"); fig.text(0.04, 0.797, "80 = melhor que 80 em cada 100 da posição; mais para fora é sempre melhor", fontsize=11.5, color=FRACO, va="top", linespacing=1.4)
    ax = fig.add_axes([0.13, 0.2, 0.33, 0.51], projection="polar"); g = np.linspace(0, 2 * np.pi, n, endpoint=False); f = lambda v: np.append(v, v[0]); ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1); ax.set_ylim(0, 100)
    for q, cor, mk in ((a, AZUL, "o"), (b, LARANJA, "D")): ax.fill(f(g), f(q["p"]), color=cor, alpha=0.22); ax.plot(f(g), f(q["p"]), "-" + mk, color=cor, lw=2.2, ms=6, mec="white", label=q["n"])
    ax.set_yticks([25, 50, 75, 100], ["25", "50", "75", ""], fontsize=9, color=FRACO); ax.grid(True, color="#dfe3e8"); ax.spines["polar"].set_color("#dfe3e8"); ax.set_xticks(g, []); ax.set_rlabel_position(360 / n / 2)
    for t, m in zip(g, NOMES): c = np.sin(t); ax.text(t, 109 if abs(c) > 0.4 else 113, m, fontsize=10.5, ha="center" if abs(c) < 0.05 else "left" if c > 0 else "right", va="center", linespacing=1.05)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.20, 0.852), frameon=False, fontsize=12.5, ncol=2, columnspacing=1.4)
    fig.text(0.62, 0.825, "As dez maiores notas do ataque", fontsize=16, fontweight="bold"); fig.text(0.62, 0.797, f"nota de 0 a 100, entre {D['frente']} meias e atacantes; média de nove estatísticas\ncom o mesmo peso. Azul: jogador da Argentina", fontsize=11.5, color=FRACO, va="top", linespacing=1.4)
    for k, x in enumerate(top):
        y = 0.695 - k * 0.0535; fig.text(0.62, y + 0.009, f"{k + 1}. {x['n']}", fontsize=13, fontweight="bold", va="center"); fig.text(0.62, y - 0.0135, f"{x['t']}, {x['m']} min", fontsize=10.5, color=FRACO, va="center")
        w = 0.165 * x["nota"] / 100; fig.add_artist(Rectangle((0.765, y - 0.013), w, 0.028, color=AZUL if x["t"] == "Argentina" else CINZA, transform=fig.transFigure)); fig.text(0.765 + w + 0.007, y + 0.001, br(x["nota"], 0), fontsize=13.5, fontweight="bold", va="center")
    return fig


def limites() -> plt.Figure:
    fig = folha("Como foi feito e o que estes números não dizem", "Todos os dados são abertos e podem ser conferidos.", "Em resumo: os números mostram como a Argentina jogou e o que andou junto com ganhar.\nEles não provam que jogar assim basta para ser campeão.", "Fonte: StatsBomb Open Data.")
    for x, t, L in ((0.04, "Como foi feito", ["Os 64 jogos da Copa de 2022, lance a lance: 172 gols, 32 seleções e 680 jogadores.", "Cada estatística da Argentina foi comparada com a das outras 31 seleções.", "O espaço em campo usa 49 mil imagens da posição dos jogadores na hora do passe.", "As disputas de pênaltis ficaram de fora de todas as contas."]),
                    (0.53, "O que os números não dizem", ["São no máximo sete jogos por seleção, contra adversários diferentes.", "Os cinco pênaltis ajudaram o ataque: sem contar pênaltis de ninguém, a Argentina passa de 3ª para 6ª em gols esperados.", "O cálculo do espaço considera os jogadores parados, porque os dados abertos não trazem a velocidade.", "A nota dos atacantes dá o mesmo peso a tudo. Centroavantes que só finalizam saem prejudicados."])):
        fig.text(x, 0.80, t, fontsize=18, fontweight="bold", color=AZUL)
        for k, l in enumerate(L):
            y = 0.725 - k * 0.135; fig.add_artist(plt.Line2D([x, x + 0.43], [y + 0.035] * 2, color="#dfe4ea", lw=1)); fig.text(x, y, "\n".join(textwrap.wrap(l, 64)), fontsize=15, va="top", linespacing=1.5)
    return fig


SLIDES = [("1_capa", capa), ("2_caminho", caminho), ("3_jeito_de_jogar", jeito), ("4_finalizacoes", finalizacoes), ("5_reacao", reacao), ("6_espaco", espaco), ("7_ritmo", ritmo), ("8_jogadores", jogadores), ("9_como_foi_feito", limites)]
if __name__ == "__main__":
    pasta = SAIDA / "Copa_2022"; pasta.mkdir(parents=True, exist_ok=True)
    with PdfPages(SAIDA / "Copa_2022_como_a_Argentina_foi_campea.pdf", metadata={"Title": "Copa de 2022: como a Argentina foi campeã", "Author": "Felipe Soares"}) as pdf:
        for k, (nome, f) in enumerate(SLIDES, 1):
            g = f()
            if k > 1: g.text(0.96, 0.02, f"{k} de {len(SLIDES)}", fontsize=10, color=FRACO, ha="right")
            pdf.savefig(g); g.savefig(pasta / f"slide_{nome}.png", dpi=90); plt.close(g)
    print("pronto:", len(SLIDES), "slides")
