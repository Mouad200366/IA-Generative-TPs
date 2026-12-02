"""Contrôles de contrats sur exemples synthétiques distincts des scénarios SAV."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.fidelite import identifiants, Passage, Selection, materialiser,ancrage_identifiant,ancrage_visuel
from src.sav import presenter_garantie
from src.outils import verifier_garantie
from src.rag.retrieval import RagStore
from src import core


def test_identifiants_variantes_et_frontieres():
    assert identifiants('Référence ZX-900, défaut R42 ; zx900, R420 et 123.') == ['ZX900','R42','R420']
    assert 'R42' not in identifiants('R420')


class Collection:
    def get(self, **kwargs):
        if kwargs.get('include') == []:return {'ids':['semantique','exact','voisin']}
        return {'ids':['semantique','exact','voisin'],
            'documents':['ZX-900 : panne générale.', 'ZX-900 : code R42 = capot ouvert.', 'ZX-900 : code R420 = filtre usé.'],
            'metadatas':[{'type':'texte'}]*3}
    def query(self, **kwargs):
        return {'ids':[['semantique']], 'documents':[['ZX-900 : panne générale.']],
                'metadatas':[[{'type':'texte'}]], 'distances':[[.1]]}


class Vecteur:
    def tolist(self):return [1.,0.]


def test_hybride_retient_code_hors_top_clip(monkeypatch):
    # Fixture explicitement simulée : le passage exact n'est pas dans le top CLIP.
    s=RagStore.__new__(RagStore);s.collection=Collection()
    monkeypatch.setattr(RagStore,'encoder',property(lambda _:SimpleNamespace(encoder_textes=lambda q:[Vecteur()])))
    r=s.rechercher('Code R42 du ZX-900 ?',type_resultat='texte',k=1)
    assert [x['id'] for x in r] == ['exact']
    assert r[0]['similarite_cosinus'] is None  # Ne pas inventer une similarité.
    assert s.rechercher('Code R43 du ZX-900 ?',type_resultat='texte') == []


@pytest.mark.parametrize('reference,extrait',[('Sinconnue','capot ouvert'),('Sbonne','capot fermé')])
def test_citation_connue_ne_suffit_pas(reference,extrait):
    source={'contenu':'Le capot est ouvert.', 'metadata':{'pdf':'synthetique.pdf','page':2}}
    texte,controle=materialiser(Selection(constat='preuves_suffisantes',passages=[Passage(reference=reference,extrait=extrait)]),{'Sbonne':source})
    assert controle['constat']=='preuves_insuffisantes' and controle['rejets']
    assert extrait not in texte


def test_restitution_exacte_sans_paraphrase_factuelle():
    source={'contenu':'Le capot est ouvert. Fermer le capot.', 'metadata':{'pdf':'synthetique.pdf','page':2}}
    texte,controle=materialiser(Selection(constat='preuves_suffisantes',passages=[Passage(reference='Sbonne',extrait='Le capot est ouvert.')]),{'Sbonne':source})
    assert 'Le capot est ouvert.' in texte and '[Sbonne]' in texte and 'page 2' in texte
    assert not controle['rejets']


def test_ancrage_code_sans_reponse_metier_codee():
    sources={'Sbonne':{'reference':'Sbonne','contenu':'ZX-900 : code R42 : capot ouvert. Fermer le capot. Autre sujet.',
                      'metadata':{'pdf':'synthetique.pdf','page':2,'type':'texte'}}}
    texte,controle=ancrage_identifiant('Que signifie le code R42 du ZX-900 ?',sources)
    assert 'capot ouvert' in texte and 'Fermer le capot' in texte and 'Autre sujet' not in texte
    assert not controle['rejets']
    assert ancrage_identifiant('Quelle vitesse pour ZX-900 ?',sources) is None
    assert ancrage_identifiant('Code R43 sur ZX-900 ?',sources)[1]['constat']=='preuves_insuffisantes'


def test_figure_recuperee_cite_sa_page_sans_certifier_le_diagnostic():
    import io,base64
    from PIL import Image
    from langchain_core.messages import HumanMessage
    buf=io.BytesIO();Image.new('RGB',(5,5),'red').save(buf,format='PNG')
    image={'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()}}
    message=HumanMessage(content=[{'type':'text','text':'Image utilisateur'},image,{'type':'text','text':'Figure [Sfigure]'},image])
    sources={'Sfigure':{'metadata':{'type':'image','pdf':'fixture.pdf','page':7}},
             'Stexte':{'reference':'Stexte','contenu':'Contenu associé à cette figure.', 'metadata':{'type':'texte','pdf':'fixture.pdf','page':7}},
             'Sautre':{'reference':'Sautre','contenu':'Autre page sans rapport.', 'metadata':{'type':'texte','pdf':'fixture.pdf','page':8}}}
    texte,controle=ancrage_visuel(message,sources)
    assert '[Stexte]' in texte and 'Autre page' not in texte
    assert controle['figure_proposee']=='Sfigure' and controle['constat']=='preuves_insuffisantes'


@pytest.mark.parametrize('numero,fragment',[('PX200-ABCD','ne permet pas de conclure'),('PX200-9999','absent du registre'),('PX200-0001','expirée'),('PX200-0042','valide')])
def test_contrats_rendus_depuis_outil_sans_extrapolation(numero,fragment):
    resultat=verifier_garantie(numero)
    texte=presenter_garantie(resultat)
    assert fragment in texte and resultat['date_reference'] in texte
    if 'conditions' in resultat:assert resultat['conditions'] in texte
    if resultat['statut']=='numero_invalide':assert 'aucune garantie' not in texte


def test_cache_bloque_reexecute_et_cles_sans_valeur(monkeypatch,tmp_path):
    monkeypatch.setattr(core,'CACHE',tmp_path)
    monkeypatch.setattr(core,'ROOT',tmp_path)
    (tmp_path/'.env').write_text('TAVILY_API_KEY=valeur-fictive-pour-test\n',encoding='utf8')
    monkeypatch.delenv('TAVILY_API_KEY',raising=False)
    config=core.configuration_services()
    assert config['cles_presentes']['TAVILY_API_KEY'] is True
    assert 'valeur-fictive-pour-test' not in json.dumps(config)
    appels=[]
    def exemple():
        appels.append(1)
        return {'statut':'bloquee'}
    core.experiment('test',exemple);core.experiment('test',exemple)
    assert len(appels)==2

