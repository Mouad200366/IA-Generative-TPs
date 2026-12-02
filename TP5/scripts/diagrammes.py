"""SVG originaux hors réseau, dérivés des graphes Mermaid réellement compilés."""
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT

def svg(fichier):
    s=fichier.read_text(encoding='utf-8')
    edges=re.findall(r'^\s*(\w+)\s+(?:-->|-\.->)(?:\|[^|]*\|)?\s+(\w+)',s,re.M)
    noms=list(dict.fromkeys(n for paire in edges for n in paire))
    if not noms:return
    if '__start__' in noms:noms.remove('__start__');noms.insert(0,'__start__')
    if '__end__' in noms:noms.remove('__end__');noms.append('__end__')
    coords={n:(440+300*math.cos(-math.pi/2+2*math.pi*i/len(noms)),290+210*math.sin(-math.pi/2+2*math.pi*i/len(noms))) for i,n in enumerate(noms)}
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="880" height="580" viewBox="0 0 880 580">',
         '<rect width="880" height="580" fill="#f7fafc"/>',
         '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L0,6 L8,3 z" fill="#44738b"/></marker></defs>']
    for a,b in edges:
        x,y=coords[a];u,v=coords[b];dx=u-x;dy=v-y
        facteur=max(abs(dx)/88,abs(dy)/30)
        if facteur<=0:continue
        out.append(f'<line x1="{x+dx/facteur:.1f}" y1="{y+dy/facteur:.1f}" x2="{u-dx/facteur:.1f}" y2="{v-dy/facteur:.1f}" stroke="#44738b" stroke-width="2" marker-end="url(#arrow)"/>')
    for n,(x,y) in coords.items():
        label={'__start__':'START','__end__':'END'}.get(n,n)
        out.append(f'<rect x="{x-85:.1f}" y="{y-26:.1f}" width="170" height="52" rx="12" fill="#e5f1f7" stroke="#44738b"/>')
        out.append(f'<text x="{x:.1f}" y="{y+5:.1f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="15" fill="#183b51">{escape(label)}</text>')
    out.append('</svg>');fichier.with_suffix('.svg').write_text('\n'.join(out),encoding='utf-8')

def main():
    from src.documentaire import construire_graphe
    from src.sav import construire_sav
    dossier=ROOT/'docs/diagrammes';dossier.mkdir(parents=True,exist_ok=True)
    for name,g in [('rag',construire_graphe()),('sav',construire_sav())]:
        (dossier/f'{name}.mmd').write_text(g.get_graph().draw_mermaid(),encoding='utf-8')
    for f in dossier.glob('*.mmd'):svg(f)
    print('Diagrammes SVG originaux produits hors réseau.')

if __name__=='__main__':main()
