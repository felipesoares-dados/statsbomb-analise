"""Executa os notebooks da pasta notebooks\\ (um kernel novo para cada um) e salva as saídas no próprio arquivo.

Uso (na pasta do projeto): python -X utf8 -E scripts\\executar_notebooks.py [Passo_01 ...]   (Python do sistema: duckdb, pandas, matplotlib)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from jupyter_client.manager import start_new_kernel

PASTA = Path(__file__).resolve().parent.parent / "notebooks"


def executar(arq: Path) -> list[str]:
    nb = json.loads(arq.read_text(encoding="utf-8"))
    kernel = nb["metadata"].get("kernelspec", {}).get("name", "python3")      # Passo_02 usa o kernel machine_learning
    km, kc = start_new_kernel(kernel_name=kernel, cwd=str(PASTA), startup_timeout=120)
    erros, n = [], 0
    try:
        for i, cel in enumerate(nb["cells"]):
            if cel["cell_type"] != "code":
                continue
            saidas = []

            def gancho(msg, saidas=saidas):
                t, c = msg["msg_type"], msg["content"]
                if t == "stream":
                    if saidas and saidas[-1]["output_type"] == "stream" and saidas[-1]["name"] == c["name"]:
                        saidas[-1]["text"] += c["text"]
                    else:
                        saidas.append({"output_type": "stream", "name": c["name"], "text": c["text"]})
                elif t in ("display_data", "execute_result"):
                    s = {"output_type": t, "data": c["data"], "metadata": c.get("metadata", {})}
                    if t == "execute_result":
                        s["execution_count"] = c["execution_count"]
                    saidas.append(s)
                elif t == "error":
                    saidas.append({"output_type": "error", "ename": c["ename"], "evalue": c["evalue"],
                                   "traceback": c["traceback"]})

            r = kc.execute_interactive("".join(cel["source"]), output_hook=gancho, timeout=900)
            n += 1
            cel["outputs"], cel["execution_count"] = saidas, n
            if r["content"]["status"] != "ok":
                erros.append(f"célula {i}: {r['content'].get('ename')}: {r['content'].get('evalue')}")
                break
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)
    arq.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return erros


def main() -> None:
    filtros = sys.argv[1:]
    falhas = 0
    for arq in sorted(PASTA.glob("Passo_*.ipynb")):
        if filtros and not any(f in arq.name for f in filtros):
            continue
        inicio = time.time()
        erros = executar(arq)
        falhas += bool(erros)
        print(f"{arq.name}: {'OK' if not erros else 'ERRO'} ({time.time() - inicio:.0f}s)", flush=True)
        for e in erros:
            print("   ", e[:600])
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
