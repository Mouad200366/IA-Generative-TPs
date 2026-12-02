"""Audit des livrables et archive locale, sans staging, commit ni accès réseau."""
import ast
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import save, sha


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT.parent)


def main():
    paths = sorted(set(git('ls-files', '-co', '--exclude-standard', '-z', '--', 'TP5').decode().split('\0')) - {''})
    files = sorted(set([ROOT.parent / p for p in paths] + [ROOT/'verification_execution.json', ROOT/'PROGRESS.md']))
    assert all(p.is_file() for p in files)
    forbidden = {'.cache', '.venv', 'supports', '__pycache__', '.langgraph_api', 'node_modules'}
    assert not any(forbidden.intersection(p.relative_to(ROOT).parts) for p in files)
    assert not any(p.name == '.env' or p.suffix in {'.safetensors', '.pt', '.pth', '.sqlite3', '.onnx'} for p in files)
    assert all(p.parent == ROOT/'data/manuels' for p in files if p.suffix.lower() == '.pdf')
    provenance = json.loads((ROOT/'data/registres/provenance.json').read_text(encoding='utf-8'))
    for name, expected in provenance['sha256'].items():
        assert sha(ROOT/'data'/name) == expected, name
    initial=ROOT/'.cache/avant_corrections_fidelite/TP5_verification_initiale.zip'
    if initial.exists():
        with zipfile.ZipFile(initial) as z:
            assert hashlib.sha256(z.read('TP5/tests/cas_sav.json')).hexdigest()==sha(ROOT/'tests/cas_sav.json'), 'Critères SAV modifiés'
    expected_notebooks = {'TP5_A_LangChain.ipynb', 'TP5_B_LangGraph.ipynb', 'TP5_C_MCP.ipynb', 'TP5_D_Systeme_Multi_Agents.ipynb'}
    assert {p.name for p in files if p.suffix == '.ipynb'} == expected_notebooks
    execution = json.loads((ROOT/'verification_execution.json').read_text(encoding='utf-8'))
    assert execution['statut'] == 'succes'
    notebooks = {};nombre_python=0
    for p in files:
        if p.suffix == '.py':
            ast.parse(p.read_text(encoding='utf-8-sig'), filename=p.name)
            nombre_python+=1
        elif p.suffix == '.json':
            json.loads(p.read_text(encoding='utf-8-sig'))
        elif p.suffix == '.ipynb':
            nb = nbformat.read(p, as_version=4); nbformat.validate(nb)
            codes = [c for c in nb.cells if c.cell_type == 'code']
            assert [c.execution_count for c in codes] == list(range(1, len(codes)+1))
            assert not any(o.output_type == 'error' for c in codes for o in c.outputs)
            assert sha(p) == execution['notebooks'][p.name]['sha256']
            notebooks[p.name] = {'cellules': len(nb.cells), 'python': len(codes), 'erreurs': 0, 'sha256': sha(p)}
    # Détection de valeurs réelles uniquement ; ne jamais afficher de secret trouvé.
    values = dotenv_values(ROOT/'.env')
    secrets = [v for k, v in values.items() if v and ('KEY' in k or 'TOKEN' in k or 'PASSWORD' in k) and len(v) >= 8]
    patterns = [r'sk-[A-Za-z0-9_-]{20,}', r'tvly-[A-Za-z0-9_-]{15,}', r'lsv2_[A-Za-z0-9_]{15,}', r'gh[pousr]_[A-Za-z0-9]{25,}', r'-----BEGIN [A-Z ]*PRIVATE KEY-----', r'(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s"<>]+']
    issues = []
    for p in files:
        if p.suffix.lower() in {'.pdf', '.png', '.jpg'}:
            continue
        content = p.read_text(encoding='utf-8-sig')
        # Dans un notebook, les antislashs des chaînes JSON sont doublés.
        normalized = content.replace('\\\\', '\\')
        if any(s in content for s in secrets) or any(re.search(pattern, normalized) for pattern in patterns):
            issues.append(p.relative_to(ROOT).as_posix())
    assert not issues, 'Contenu à retirer avant archive : ' + ', '.join(issues)
    changed = git('diff', '--name-only', 'HEAD').decode().splitlines()
    untracked = git('ls-files', '--others', '--exclude-standard').decode().splitlines()
    assert all(p.startswith('TP5/') for p in changed + untracked), 'Modification hors TP5'
    subprocess.run(['git', 'diff', '--check'], cwd=ROOT.parent, check=True, capture_output=True)
    report = {'date_utc': datetime.now(timezone.utc).isoformat(), 'statut': 'succes',
              'notebooks': notebooks, 'provenance_conforme': True, 'autres_TP_inchanges': True,
              'fichiers_python_verifies':nombre_python,
              'criteres_sav_inchanges': True if initial.exists() else None,
              'controle_secrets_et_chemins': 'aucune occurrence détectée dans les livrables textuels',
              'perimetre': 'Livrables TP5 ; copie locale privée des supports et caches exclue',
              'commit_effectue': False, 'push_effectue': False}
    save(ROOT/'verification_livrables.json', report)
    files = sorted(set(files + [ROOT/'verification_livrables.json', ROOT/'verification_execution.json', ROOT/'PROGRESS.md']))
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    destination = ROOT/'.cache/TP5_verification_ChatGPT.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'TP5/' + p.relative_to(ROOT).as_posix())
        z.writestr('MANIFEST_SHA256.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for name, digest in manifest.items():
            assert hashlib.sha256(z.read('TP5/'+name)).hexdigest() == digest
    save(ROOT/'.cache/archive_verification.json', {'fichier': destination.name, 'sha256': sha(destination), 'fichiers': len(manifest), 'octets': destination.stat().st_size, 'integrite': 'validee'})
    print(f'Archive vérifiée : {len(manifest)} fichiers ; {destination.stat().st_size} octets.')


if __name__ == '__main__':
    main()
