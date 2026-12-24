"""Faz o PDF da Copa abrir com uma página por vez (precisa do pymupdf)."""
from pathlib import Path

import pymupdf

arq = Path(__file__).resolve().parents[1] / "relatorios" / "slides" / "Copa_2022_como_a_Argentina_foi_campea.pdf"
d = pymupdf.open(arq); d.set_pagelayout("SinglePage"); d.save(f"{arq}.t", garbage=3, deflate=True); d.close()
Path(f"{arq}.t").replace(arq)
d = pymupdf.open(arq); print(len(d), "páginas |", d.xref_get_key(d.pdf_catalog(), "PageLayout"))
