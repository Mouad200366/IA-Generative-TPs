"""Paramètres TP5 : stockage distinct du TP3 et modèles existants en lecture."""
import hashlib
import json
import os
from dataclasses import dataclass,field
from pathlib import Path
from urllib.parse import urlparse

from src.core import ROOT,MODEL,save

EMBEDDING={'model':'ViT-B-32','pretrained':'laion2b_s34b_b79k','dimension':512,
           'chunk_tokens':60,'overlap':10,'metric':'cosine'}
FINGERPRINT=hashlib.sha256(json.dumps(EMBEDDING,sort_keys=True).encode()).hexdigest()[:12]

@dataclass
class Settings:
    data:Path=field(default_factory=lambda:ROOT/'.cache/rag')
    model:str=MODEL
    ollama_url:str=field(default_factory=lambda:os.getenv('OLLAMA_BASE_URL','http://127.0.0.1:11434'))
    clip_device:str='cpu'

    def __post_init__(self):
        self.data=Path(self.data).resolve()
        if not self.data.is_relative_to(ROOT):raise ValueError('Stockage TP5 exclusivement.')
        self.data.mkdir(parents=True,exist_ok=True)
        if urlparse(self.ollama_url).hostname not in {'127.0.0.1','localhost','::1'}:
            raise ValueError('Ollama local requis.')

    def chemin(self,relatif):
        p=(self.data/relatif).resolve()
        if not p.is_relative_to(self.data):raise ValueError('Chemin hors du stockage autorisé.')
        return p

def lire_json(p,default=None):
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else default

def ecrire_json(p,data):save(p,data)

def poids_clip():
    explicite=os.getenv('TP5_CLIP_WEIGHTS')
    candidats=[Path(explicite)] if explicite else list((ROOT.parent/'TP3/data/models').rglob('open_clip_model.safetensors'))
    if not candidats or not candidats[0].is_file():
        raise FileNotFoundError('Définir TP5_CLIP_WEIGHTS vers les poids OpenCLIP existants ; aucun téléchargement automatique.')
    return candidats[0]
