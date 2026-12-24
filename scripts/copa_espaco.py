r"""Mapas de espaço (fotos 360) das 32 seleções da Copa de 2022: mesma conta de notebooks/src/pitch_control.py, uma vez para todas.
Saída: painel_copa/espaco.json. Uso (ambiente machine_learning): python -X utf8 scripts/copa_espaco.py PARTE DE_QUANTAS | juntar"""
import json
import sys
import time
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P / "notebooks")); T = P / "painel_copa"
from src import pitch_control as pc  # noqa: E402

if sys.argv[1] == "juntar":
    z = [np.load(f, allow_pickle=True) for f in sorted(T.glob("esp_*.npz"))]
    soma, cont = sum(x["soma"] for x in z), sum(x["cont"] for x in z); nomes = list(z[0]["nomes"])
    med = soma[0] / np.maximum(cont[0], 1); out = {}
    red = lambda g, c: [None if n < 30 else round(100 * float(v)) for v, n in zip(g.reshape(18, 2, 12, 2).mean((1, 3)).ravel(), c.reshape(18, 2, 12, 2).mean((1, 3)).ravel())]
    for k, t in enumerate(nomes):
        a, b = 1 + 2 * k, 2 + 2 * k
        out[t] = {"gerou": red(soma[a] / np.maximum(cont[a], 1) - med, cont[a]), "deu": red(soma[b] / np.maximum(cont[b], 1) - med, cont[b])}
    (T / "espaco.json").write_text(json.dumps(out), encoding="utf-8"); np.savez_compressed(T / "espaco_total.npz", soma=soma, cont=cont, nomes=nomes)
    print("seleções:", len(out), "| fotos:", int(sum(x["n"] for x in z)))
else:
    i, n = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time()
    ev, q, j = pc.carregar_passes_360(43, 106); ev = ev.reset_index(drop=True); nomes = sorted(ev.team_name.astype(str).unique())
    adv = ev.groupby("match_id").team_name.agg(lambda s: set(s.astype(str))); outro = np.array([next(iter(adv[m] - {t}), "") for m, t in zip(ev.match_id, ev.team_name.astype(str))])
    k = np.arange(len(ev)) % n == i; ev, outro = ev[k].reset_index(drop=True), outro[k]; j = j[j.event_uuid.isin(set(ev.id))]
    tm = ev.team_name.astype(str).to_numpy(); g = {"media": np.ones(len(ev), bool)}
    for t in nomes:
        g[t], g["x " + t] = tm == t, outro == t
    s, c, _ = pc.controle(ev, q, j, g, lote=600)
    np.savez_compressed(T / f"esp_{i}.npz", soma=np.stack(list(s.values())), cont=np.stack(list(c.values())), nomes=nomes, n=len(ev)); print(i, len(ev), f"{time.time() - t0:.0f}s")
