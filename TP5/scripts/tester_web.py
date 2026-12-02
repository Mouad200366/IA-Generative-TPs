"""Deux recherches réelles séparées, sans secret dans les preuves publiques."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import CACHE,save
from src.demos_web import web

if __name__=='__main__':
    r=web();save(CACHE/'web_reel_complet.json',r)
    print('DuckDuckGo :',r['duckduckgo']['statut'],'; Tavily :',r['tavily']['statut'])
