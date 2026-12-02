"""Ingestion unique du corpus synthétique ; réutilisation à empreintes identiques."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,save
from src.rag.retrieval import RagStore

def main():
    store=RagStore()
    result=[store.indexer(p) for p in sorted((ROOT/'data/manuels').glob('*.pdf'))]
    save(ROOT/'.cache/indexation.json',result)
    print(result)

if __name__=='__main__':main()
