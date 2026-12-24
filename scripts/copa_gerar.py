"""Junta painel_copa/modelo.html, dados.json e o logo da StatsBomb em painel_copa/index.html (abre com dois cliques). Uso: python scripts/copa_gerar.py"""
import base64
import io
from pathlib import Path

from PIL import Image

R = Path(__file__).resolve().parents[1]; P = R / "painel_copa"
im = Image.open(R / "referencias/imagens/statsbomb_logo_capa.png"); im.thumbnail((360, 80)); b = io.BytesIO(); im.save(b, "PNG", optimize=True)
d = (P / "dados.json").read_text(encoding="utf-8").replace("</", "<\\/")
for errado, certo in (("Enzo Fernandez", "Enzo Fernández"), ("Alexis MacAllister", "Alexis Mac Allister")):      # grafia da StatsBomb
    d = d.replace(errado, certo)
h = (P / "modelo.html").read_text(encoding="utf-8").replace("/*LOGO*/", "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), 1).replace("/*DADOS*/", d, 1)
(P / "index.html").write_text(h, encoding="utf-8", newline="\n"); print("index.html:", len(h.encode()) // 1024, "KB")
