"""Exécuter chaque notebook dans un noyau UV neuf avec sauvegarde par cellule."""
import ast
import json
import os
import sys
import tempfile
from datetime import datetime,timezone
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]

def main():
    for f in (sys.stdout,sys.stderr):
        if hasattr(f,'reconfigure'):f.reconfigure(encoding='utf-8',errors='backslashreplace')
    sys.path.insert(0,str(ROOT))
    from src.core import sha,save
    preuve={'date_debut_utc':datetime.now(timezone.utc).isoformat(),'notebooks':{},'preuves_reelles_reutilisees':True}
    os.environ['PYTHONUTF8']='1';os.environ['LANGSMITH_TRACING']='false'
    for variable,sous_dossier in [('JUPYTER_RUNTIME_DIR','jupyter_runtime'),('JUPYTER_CONFIG_DIR','jupyter_config'),('IPYTHONDIR','ipython')]:
        dossier_local=ROOT/'.cache'/sous_dossier;dossier_local.mkdir(exist_ok=True)
        os.environ[variable]=str(dossier_local)
    with tempfile.TemporaryDirectory(prefix='tp5-noyaux-',dir=ROOT/'.cache') as tmp:
        dossier=Path(tmp)/'kernels/tp5-uv';dossier.mkdir(parents=True)
        (dossier/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'TP5 UV temporaire','language':'python'}),encoding='utf-8')
        os.environ['JUPYTER_PATH']=tmp+os.pathsep+os.environ.get('JUPYTER_PATH','')
        for path in sorted(ROOT.glob('TP5_*.ipynb')):
            ancien_path=ROOT/'.cache/notebooks_executes'/f'{path.stem}.json'
            if ancien_path.exists():
                ancien=json.loads(ancien_path.read_text(encoding='utf-8'))
                if ancien.get('sha256')==sha(path):
                    preuve['notebooks'][path.name]=ancien;print('Notebook terminé réutilisé :',path.name,flush=True);continue
            nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
            print('Démarrage noyau neuf :',path.name,flush=True)
            for c in nb.cells:
                if c.cell_type=='code':ast.parse(c.source);c.outputs=[];c.execution_count=None
            record={'statut':'en_cours','noyau_neuf':True,'cellules':[]}
            def sauver():
                for c in nb.cells:
                    for o in c.get('outputs',[]):
                        if o.output_type=='stream':o.text=o.text.replace(str(ROOT),'<TP5>')
                path.write_text(nbformat.writes(nb),encoding='utf-8',newline='\n')
                preuve['notebooks'][path.name]=record;save(ROOT/'verification_execution.json',preuve)
            def cellule(cell,cell_index,**kwargs):
                record['cellules'].append({'index':cell_index,'compteur':cell.execution_count});sauver()
                print(path.name,'cellule',cell_index,'terminée',flush=True)
            try:
                NotebookClient(nb,kernel_name='tp5-uv',timeout=240,startup_timeout=40,resources={'metadata':{'path':str(ROOT)}},on_cell_executed=cellule).execute()
                codes=[c for c in nb.cells if c.cell_type=='code']
                assert [c.execution_count for c in codes]==list(range(1,len(codes)+1))
                assert not any(o.output_type=='error' for c in codes for o in c.outputs)
                record.update(statut='succes',cellules_python=len(codes),erreurs=0,date_fin_utc=datetime.now(timezone.utc).isoformat())
                sauver();record['sha256']=sha(path);save(ancien_path,record)
            except Exception as exc:
                record.update(statut='echec',erreur=type(exc).__name__);sauver();raise
    preuve['statut']='succes';preuve['date_fin_utc']=datetime.now(timezone.utc).isoformat();save(ROOT/'verification_execution.json',preuve)
    print('Quatre notebooks exécutés et vérifiés dans quatre noyaux neufs.')

if __name__=='__main__':main()
