param([ValidateSet('start','status')][string]$Action='status')
$ErrorActionPreference='Stop'
$tp5Root=Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8='1'
$env:LANGSMITH_TRACING='false'
foreach($tp5Port in @(2024,8505)){
    $tp5Ecoute=Get-NetTCPConnection -LocalPort $tp5Port -State Listen -ErrorAction SilentlyContinue
    if($Action -eq 'status' -or $tp5Ecoute){
        Write-Output "Port $tp5Port : écoute=$([bool]$tp5Ecoute)."
        continue
    }
    if($tp5Port -eq 2024){
        $tp5Exe=Join-Path $tp5Root '.venv/Scripts/langgraph.exe'
        $tp5Arguments=@('dev','--config',(Join-Path $tp5Root 'langgraph.json'),'--no-browser','--no-reload','--allow-blocking','--host','127.0.0.1','--port','2024')
        $tp5Nom='studio'
    } else {
        $tp5Exe=Join-Path $tp5Root '.venv/Scripts/python.exe'
        $tp5Arguments=@('-X','utf8','-m','streamlit','run',(Join-Path $tp5Root 'app.py'),'--server.address','127.0.0.1','--server.port','8505','--server.headless','true','--browser.gatherUsageStats','false')
        $tp5Nom='streamlit'
    }
    $tp5Proc=Start-Process -FilePath $tp5Exe -ArgumentList $tp5Arguments -WorkingDirectory $tp5Root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $tp5Root ".cache/$($tp5Nom)_stdout.log") -RedirectStandardError (Join-Path $tp5Root ".cache/$($tp5Nom)_stderr.log")
    @{nom=$tp5Nom;pid=$tp5Proc.Id;port=$tp5Port} | ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $tp5Root ".cache/service_$tp5Nom.json")
    Write-Output "$tp5Nom : lancé localement sur $tp5Port."
}
