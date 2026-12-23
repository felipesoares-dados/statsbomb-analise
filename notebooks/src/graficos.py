"""Ajudantes de gráficos: campo de futebol em metros e gravação das figuras."""
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle

from .config import CAMPO_X, CAMPO_Y, IMAGENS

J = 0.9144   # jarda em metros


def campo(ax, cor="#5f6368"):
    """Desenha o campo da StatsBomb em metros (109,7 x 73,2), ataque da esquerda para a direita."""
    kw = dict(fill=False, edgecolor=cor, linewidth=1)
    ax.add_patch(Rectangle((0, 0), CAMPO_X, CAMPO_Y, **kw))
    ax.plot([CAMPO_X / 2] * 2, [0, CAMPO_Y], color=cor, linewidth=1)
    ax.add_patch(Circle((CAMPO_X / 2, CAMPO_Y / 2), 10 * J, **kw))
    for x0, lado in ((0, 1), (CAMPO_X, -1)):
        ax.add_patch(Rectangle((x0 if lado == 1 else x0 - 18 * J, 18 * J), 18 * J, 44 * J, **kw))   # grande área
        ax.add_patch(Rectangle((x0 if lado == 1 else x0 - 6 * J, 30 * J), 6 * J, 20 * J, **kw))     # pequena área
        ax.add_patch(Arc((x0 + lado * 12 * J, CAMPO_Y / 2), 20 * J, 20 * J,
                         theta1=-53 if lado == 1 else 127, theta2=53 if lado == 1 else 233, edgecolor=cor, linewidth=1))
    ax.set_xlim(-2, CAMPO_X + 2); ax.set_ylim(CAMPO_Y + 2, -2)          # y para baixo, como na StatsBomb
    ax.set_aspect("equal"); ax.axis("off")
    return ax


def salvar_figura(fig, nome, dpi=150):
    """Grava a figura em relatorios\\imagens\\<nome>.png."""
    IMAGENS.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGENS / f"{nome}.png", dpi=dpi, bbox_inches="tight")
