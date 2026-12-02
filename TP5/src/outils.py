"""Outils typés : calcul, données simulées, web et garantie en lecture seule."""
import json
import math
import os
import re
from datetime import date

from langchain.tools import tool
from src.core import ROOT


@tool
def calculer(a:float,b:float,operation:str='addition')->float:
    """Additionne, multiplie ou divise deux nombres finis. operation : addition, multiplication, division."""
    if not math.isfinite(a) or not math.isfinite(b):raise ValueError('Nombres finis requis.')
    if operation=='addition':return a+b
    if operation=='multiplication':return a*b
    if operation=='division':
        if b==0:raise ZeroDivisionError('Division par zéro.')
        return a/b
    raise ValueError('Opération inconnue.')


@tool
def get_employee_infos(name:str)->dict:
    """Retourne les informations SIMULÉES d'un employé pour une démonstration pédagogique."""
    if not name.strip() or len(name)>80:raise ValueError('Nom de 1 à 80 caractères requis.')
    return {'name':name.strip(),'salary':23000,'seniority':12,'devise':'MAD','donnees_simulees':True}


@tool
def search(query:str)->dict:
    """Recherche documentaire web réelle via Tavily ; signale explicitement une clé absente ou une erreur."""
    if not query.strip() or len(query)>500:raise ValueError('Requête de 1 à 500 caractères requise.')
    if not os.getenv('TAVILY_API_KEY'):return {'statut':'bloquee','raison':'TAVILY_API_KEY absente','resultats':[]}
    from langchain_tavily import TavilySearch
    try:
        r=TavilySearch(max_results=3,search_depth='basic',include_raw_content=False).invoke({'query':query})
        return {'statut':'validee','resultats':r}
    except Exception as exc:
        return {'statut':'bloquee','raison':type(exc).__name__,'resultats':[]}


def verifier_garantie(numero_serie,date_reference=None):
    registre=json.loads((ROOT/'data/registres/garanties.json').read_text(encoding='utf-8'))
    reference=date.fromisoformat(date_reference or registre['date_reference'])
    numero=(numero_serie or '').strip().upper()
    if not numero:return {'statut':'numero_manquant','date_reference':str(reference),'donnees_fictives':True}
    if not re.fullmatch(r'[A-Z][A-Z0-9]{1,12}-[0-9]{4}',numero):
        return {'statut':'numero_invalide','numero_serie':numero,'date_reference':str(reference),'donnees_fictives':True}
    item=registre['garanties'].get(numero)
    if item is None:return {'statut':'inconnu','numero_serie':numero,'date_reference':str(reference),'donnees_fictives':True}
    valide=date.fromisoformat(item['debut'])<=reference<=date.fromisoformat(item['fin'])
    statut='valide' if valide else ('expiree' if reference>date.fromisoformat(item['fin']) else 'non_commencee')
    return {**item,'statut':statut,'numero_serie':numero,'date_reference':str(reference),'donnees_fictives':True}


@tool
def consulter_garantie(numero_serie:str)->dict:
    """Consulte uniquement le registre fictif en lecture seule, à sa date de référence explicite. Ne crée aucune garantie."""
    return verifier_garantie(numero_serie)
