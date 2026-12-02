"""Node portable officiel TP5, uniquement pour résoudre l'erreur libuv du Node système."""
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'.cache'

def main():
    manifeste=CACHE/'node_portable.json'
    if manifeste.exists():print('Node portable déjà préparé.');return
    with urllib.request.urlopen('https://nodejs.org/dist/index.json',timeout=30) as r:versions=json.load(r)
    version=next(x['version'] for x in versions if x['version'].startswith('v24.') and 'win-x64-zip' in x['files'])
    nom=f'node-{version}-win-x64.zip';url=f'https://nodejs.org/dist/{version}/'
    with urllib.request.urlopen(url+'SHASUMS256.txt',timeout=30) as r:checksums=r.read().decode()
    attendu=next(l.split()[0] for l in checksums.splitlines() if l.split()[-1]==nom)
    archive=CACHE/nom
    if not archive.exists():
        with urllib.request.urlopen(url+nom,timeout=60) as r:archive.write_bytes(r.read())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==attendu
    dest=CACHE/'node_portable';dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:z.extractall(dest)
    info={'version':version,'source':url+nom,'sha256':attendu,'node':(dest/nom[:-4]/'node.exe').relative_to(ROOT).as_posix(),
        'motif':'Erreur libuv UV_HANDLE_CLOSING du Node système 24.11.1 à la fermeture du CLI Inspector sous Windows ; installation portable TP5 uniquement.'}
    manifeste.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
