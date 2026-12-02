"""Une vérification réelle du modèle local ; aucune API payante."""
import base64
import importlib.metadata
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from pydantic import BaseModel
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from src.core import CACHE,MODEL,SECOND_MODEL,model,save,trace

@tool
def additionner(a:int,b:int)->int:
    """Calcule la somme de deux entiers avec exactitude."""
    return a+b

class Sortie(BaseModel):
    ville:str
    pays:str

def main():
    p=CACHE/'capacites.json'
    if p.exists():
        print(p.read_text(encoding='utf-8'));return
    m=model(tokens=200)
    appel=m.bind_tools([additionner]).invoke('Utilise obligatoirement additionner avec a=7 et b=5.')
    structure=m.with_structured_output(Sortie,method='json_schema').invoke('Extrais la ville et le pays : Rabat se trouve au Maroc.')
    im=Image.new('RGB',(400,220),'white');d=ImageDraw.Draw(im)
    d.rectangle((20,30,180,190),fill='red');d.ellipse((220,30,380,190),fill='blue')
    imagepath=CACHE/'controle_vision.png';im.save(imagepath)
    url='data:image/png;base64,'+base64.b64encode(imagepath.read_bytes()).decode()
    vision=m.invoke([HumanMessage(content=[{'type':'text','text':'Décris les deux formes et leurs couleurs de gauche à droite, en français.'},
                    {'type':'image_url','image_url':{'url':url}}])])
    second=model(SECOND_MODEL,tokens=100).invoke('Réponds en une phrase : à quoi sert un assistant pédagogique ?')
    r={'modele_principal':MODEL,'second_modele':SECOND_MODEL,'tool_calling':trace([appel]),
       'appels_tool_valides':any(t['name']=='additionner' and t['args']=={'a':7,'b':5} for t in appel.tool_calls),
       'sortie_structuree':structure.model_dump(),'vision':vision.content,'second_modele_reponse':second.content,
       'versions':{n:importlib.metadata.version(n) for n in ['langchain','langgraph','langchain-ollama','mcp','torch','chromadb','open-clip-torch']}}
    save(p,r);print(json.dumps(r,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
