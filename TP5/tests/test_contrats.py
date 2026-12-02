"""Tests locaux sans appel LLM ; les intégrations réelles sont évaluées séparément."""
import json
import sys
from pathlib import Path
import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage,ToolMessage

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,sha
from src.outils import calculer,get_employee_infos,verifier_garantie
from src.documentaire import resoudre_image,normaliser_resultat
from src.sav import Classification,construire_sav,extraire_numero
from src.mcp_client import client
from src.demos_web import repl_predefini


@pytest.mark.parametrize('numero,statut',[
    ('PX200-0042','valide'),('PX200-0001','expiree'),('PX200-9999','inconnu'),
    ('PX200-ABCD','numero_invalide'),('','numero_manquant'),('../registres','numero_invalide')])
def test_registre_reel_fictif_en_lecture_seule(numero,statut):
    p=ROOT/'data/registres/garanties.json';avant=sha(p)
    r=verifier_garantie(numero,'2026-11-27')
    assert r['statut']==statut and r['date_reference']=='2026-11-27'
    assert sha(p)==avant and r['donnees_fictives']


@pytest.mark.parametrize('jour,statut',[('2026-02-28','non_commencee'),('2026-03-01','valide'),('2028-02-29','valide'),('2028-03-01','expiree')])
def test_bornes_date_injectable(jour,statut):
    assert verifier_garantie('PX200-0042',jour)['statut']==statut


@pytest.mark.parametrize('ref',['../../.env','C:/secret','img_inconnue','file:///data','img_px200_01/../x'])
def test_aucun_chemin_arbitraire(ref):
    with pytest.raises(ValueError):resoudre_image(ref)


def test_deux_images_differentes_du_registre():
    a=resoudre_image('img_px200_01');b=resoudre_image('img_px200_02')
    assert a.is_file() and b.is_file() and sha(a)!=sha(b)


def test_categories_strictes_et_sans_champ_ajoute():
    assert Classification(categories=['documentation']).categories==['documentation']
    assert Classification(categories=['documentation','garantie']).categories==['documentation','garantie']
    with pytest.raises(ValidationError):Classification(categories=['paiement'])
    with pytest.raises(ValidationError):Classification(categories=['garantie'],reponse='inventée')


def test_numero_extrait_sans_inventer_un_identifiant():
    assert extraire_numero('Mon imprimante est-elle sous garantie ?') is None
    assert extraire_numero('Garantie de PX200-9999 ?')=='PX200-9999'
    assert extraire_numero('Garantie du numéro invalide PX200-ABCD')=='PX200-ABCD'
    assert extraire_numero('Comparer PX200-0042 et PX200-0001') is None


def test_topologie_sav_exclusive_et_retour_orchestrateur():
    g=construire_sav().get_graph()
    edges={(e.source,e.target) for e in g.edges}
    assert ('__start__','orchestrateur') in edges
    assert ('agent_documentaire','orchestrateur') in edges and ('agent_garantie','orchestrateur') in edges
    assert ('agent_documentaire','agent_garantie') not in edges
    assert ('agent_garantie','agent_documentaire') not in edges
    assert ('orchestrateur','__end__') in edges


def test_reference_inventee_detectee_sans_masquer_la_reponse():
    # Fixture de test explicitement simulée, sans appel au modèle ni à l'index.
    source={'reference':'S123456789abc','id':'fixture','contenu':'Bac fermé.',
            'metadata':{'pdf':'fixture.pdf','page':1,'type':'texte'}}
    tool=ToolMessage(content=json.dumps({'sources':[source]}),name='rechercher_documents',tool_call_id='fixture')
    r=normaliser_resultat({'messages':[tool,AIMessage(content='Fait non justifié [S:manuel.pdf, page 17].')]})
    assert r['statut']=='references_invalides' and r['references_inconnues']==['S:manuel.pdf, page 17']
    assert 'page 17' in r['texte']


def test_client_mcp_refuse_serveur_externe():
    with pytest.raises(ValueError):client('rag','https://exemple.invalid/mcp')


def test_outils_simules_valident_parametres():
    assert get_employee_infos.invoke({'name':'EmployeDemo'})['donnees_simulees']
    with pytest.raises(ValueError):get_employee_infos.invoke({'name':''})
    with pytest.raises(ZeroDivisionError):calculer.invoke({'a':5,'b':0,'operation':'division'})
    assert calculer.invoke({'a':18,'b':27,'operation':'multiplication'})==486


def test_repl_interdit_code_libre_avant_execution():
    with pytest.raises(ValueError):repl_predefini('import os')


def test_corpus_original_empreintes_et_absence_licence_attribuee():
    r=json.loads((ROOT/'data/registres/provenance.json').read_text(encoding='utf-8'))
    assert r['donnees_fictives'] and r['aucune_licence_attribuee']
    for f,h in r['sha256'].items():assert sha(ROOT/'data'/f)==h
