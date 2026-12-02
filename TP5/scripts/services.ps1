param([ValidateSet('start','restart','status')][string]$Action='status')
$ErrorActionPreference='Stop'
$tp5Root=Split-Path -Parent $PSScriptRoot
$tp5Python=Join-Path $tp5Root '.venv\Scripts\python.exe'
$tp5Services=@(@{Nom='demo';Port=24000;Fichier='mcp_demo_server.py'},@{Nom='rag';Port=24001;Fichier='mcp_rag_server.py'})
foreach($tp5Service in $tp5Services){
    $tp5Ecoute=Get-NetTCPConnection -LocalPort $tp5Service.Port -State Listen -ErrorAction SilentlyContinue
    if($Action -eq 'restart' -and $tp5Ecoute){
        $tp5Processus=Get-CimInstance Win32_Process -Filter "ProcessId=$($tp5Ecoute[0].OwningProcess)"
        if($tp5Processus.CommandLine -notlike "*$($tp5Service.Fichier)*"){throw 'Le port est utilisé par un autre service ; aucun arrêt.'}
        Stop-Process -Id $tp5Processus.ProcessId
        $tp5Ecoute=$null
    }
    if($Action -ne 'status' -and -not $tp5Ecoute){
        $tp5Proc=Start-Process -FilePath $tp5Python -ArgumentList '-X','utf8',$tp5Service.Fichier -WorkingDirectory $tp5Root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $tp5Root ".cache/mcp_$($tp5Service.Nom)_stdout.log") -RedirectStandardError (Join-Path $tp5Root ".cache/mcp_$($tp5Service.Nom)_stderr.log")
        Write-Output "$($tp5Service.Nom) : processus local lancé ($($tp5Proc.Id))."
    } else {Write-Output "$($tp5Service.Nom) : écoute=$([bool]$tp5Ecoute), port=$($tp5Service.Port)."}
}
