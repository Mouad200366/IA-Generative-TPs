"""Interface commune B/D ; le RAG utilise le graphe partagé, le SAV son orchestrateur."""
import asyncio
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.core import ROOT
from src.documentaire import construire_graphe,normaliser_resultat,importer_image,resoudre_image
from src.sav import construire_sav

st.set_page_config(page_title='TP5 — Agents et SAV fictif',page_icon='🧭',layout='wide')
st.title('TP5 — Agents et service après-vente')
st.caption('Hachoum Mouad · Pr. Mohamed Youssfi · IA Générative Multimodale · 2026-2027')
st.info('Démonstration pédagogique : manuels, appareils, employés et garanties entièrement fictifs.')

if 'sessions' not in st.session_state:st.session_state.sessions={'Conversation 1':{'id':str(uuid.uuid4()),'historique':[]}}
if 'graphe_rag' not in st.session_state:st.session_state.graphe_rag=construire_graphe(InMemorySaver())

with st.sidebar:
    mode=st.radio('Mode',['Chatbot documentaire','Service après-vente'])
    choix=st.selectbox('Conversation',list(st.session_state.sessions))
    if st.button('Nouvelle conversation'):
        nom='Conversation '+str(len(st.session_state.sessions)+1)
        st.session_state.sessions[nom]={'id':str(uuid.uuid4()),'historique':[]};st.rerun()
    if st.button('Réinitialiser cette conversation'):
        st.session_state.sessions[choix]={'id':str(uuid.uuid4()),'historique':[]};st.rerun()
    image_option=st.selectbox('Image de démonstration',['Aucune','img_px200_01','img_px200_02'])
    fichier=st.file_uploader('Importer une image',type=['png','jpg','jpeg'])
    st.caption('Les imports sont enregistrés dans un registre local contrôlé ; aucun chemin arbitraire.')
    st.caption('Pour une garantie, indiquez le numéro de série dans la question, par exemple PX200-0042.')

session=st.session_state.sessions[choix]
image_ref=None if image_option=='Aucune' else image_option
if fichier:
    try:image_ref=importer_image(fichier.getvalue())
    except Exception as exc:st.error('Import refusé : '+str(exc))
if image_ref:
    st.image(str(resoudre_image(image_ref)),caption='Image jointe à la prochaine question',width=400)


def afficher(r):
    st.markdown(r.get('reponse_finale',r.get('texte','')))
    if r.get('categorie') or r.get('agent_selectionne'):
        st.caption(f"Catégorie : {r.get('categorie')} · Agent : {r.get('agent_selectionne')} · Statut : {r.get('statut')}")
    sources=r.get('sources',[])
    if sources:
        with st.expander('Sources et passages cités'):
            for s in sources:
                m=s['metadata'];st.markdown(f"**[{s['reference']}] {m['pdf']} — page {m['page']}**")
                st.write(s['contenu'])
                if m['type']=='image':
                    from src.documentaire import store
                    st.image(str(store().image_source(s['id'])),width=450)
    with st.expander('Appels d’outils et preuves récupérées'):
        st.json(r.get('traces',[]))
        if r.get('preuves_recuperees'):st.json(r['preuves_recuperees'])


for item in session['historique']:
    with st.chat_message('user'):st.write(item['question'])
    with st.chat_message('assistant'):afficher(item['resultat'])
question=st.chat_input('Posez une question sur le manuel ou la garantie fictive')
if question:
    with st.chat_message('user'):st.write(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Recherche et appel des agents locaux…'):
                if mode=='Chatbot documentaire':
                    r=st.session_state.graphe_rag.invoke({'messages':[HumanMessage(content=question)],'image_ref':image_ref,'appels':0,'relectures':0,'images_transmises':0},
                        {'configurable':{'thread_id':session['id']},'recursion_limit':14})
                    resultat=normaliser_resultat(r)
                else:
                    # Chaque asyncio.run crée sa boucle : ne pas réutiliser un client
                    # asynchrone d'une boucle fermée. Le SAV n'a pas de checkpointer.
                    resultat=asyncio.run(construire_sav().ainvoke({'question':question,'image_ref':image_ref,'traces':[],'visites':0},
                        {'recursion_limit':8}))
            afficher(resultat);session['historique'].append({'question':question,'resultat':resultat})
        except Exception as exc:
            st.error('La demande a échoué : '+type(exc).__name__+'. Vérifiez Ollama et les services MCP locaux.')
