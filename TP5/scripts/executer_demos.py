"""Exécuter séparément les démonstrations ; preuves réutilisées à code identique."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import experiment
from src.demos_langchain import simple_memoire_outils,middlewares,garde_fous,hitl
from src.demos_langgraph import bases,agent_outils_memoire,hitl_graphe

SCENARIOS={'a1_a3':simple_memoire_outils,'a5_middlewares':middlewares,'a5_guardrails':garde_fous,
           'a5_hitl':hitl,'b1_bases':bases,'b1_agent':agent_outils_memoire,'b1_hitl':hitl_graphe}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('scenarios',nargs='*',choices=list(SCENARIOS));args=parser.parse_args()
    for name in args.scenarios or SCENARIOS:
        print('DÉBUT',name,flush=True)
        r=experiment(name,SCENARIOS[name],['src/outils.py'] if name in ['a1_a3','b1_agent'] else [])
        print('FIN',name,round(r['secondes'],2),'s ; preuve sauvegardée.',flush=True)

if __name__=='__main__':main()
