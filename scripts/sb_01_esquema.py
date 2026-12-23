"""Passo 1: varre TODOS os arquivos e registra todas as colunas que existem (e os tipos).

Sem isso cada temporada teria colunas diferentes. Com o esquema completo,
toda tabela limpa sai com as mesmas colunas, mesmo as que vierem vazias.
"""
import collections
import json
import sys
import time

from sb_comum import BRUTOS, REFERENCIAS, achatar, arquivos_eventos, ler_json

tipos = collections.defaultdict(collections.Counter)
listas = collections.defaultdict(collections.Counter)
por_tipo = collections.defaultdict(collections.Counter)  # coluna -> tipos de evento em que aparece
duplicados = 0
n_ev = 0
t0 = time.time()
arqs = arquivos_eventos()
for i, arq in enumerate(arqs, 1):
    ids = set()  # por partida (o conjunto global não cabe na RAM; o cruzado é conferido no parquet)
    for ev in ler_json(arq):
        plano, lst = achatar(ev)
        n_ev += 1
        if plano["id"] in ids:
            duplicados += 1
        ids.add(plano["id"])
        tn = plano.get("type_name")
        for c, v in plano.items():
            tipos[c][type(v).__name__] += 1
            por_tipo[c][tn] += 1
        for c, v in lst.items():
            listas[c][len(v)] += 1
            for item in v:
                for c2, v2 in achatar(item)[0].items():
                    tipos[f"{c}.{c2}"][type(v2).__name__] += 1
    if i % 250 == 0:
        print(f"{i}/{len(arqs)} arquivos, {n_ev:,} eventos, {time.time()-t0:.0f}s", flush=True)

esquema = {
    "eventos": n_ev,
    "arquivos": len(arqs),
    "ids_duplicados": duplicados,
    "colunas": {c: {"tipos": dict(t), "linhas": sum(t.values()),
                    "tipos_de_evento": dict(por_tipo[c].most_common(8))} for c, t in sorted(tipos.items())},
}
(REFERENCIAS / "esquema_eventos.json").write_text(json.dumps(esquema, ensure_ascii=False, indent=1), encoding="utf-8")
print("FIM", n_ev, "eventos", len(tipos), "colunas", "duplicados", duplicados, f"{time.time()-t0:.0f}s")
