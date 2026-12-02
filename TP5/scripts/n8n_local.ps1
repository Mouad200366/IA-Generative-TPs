param([ValidateSet('prepare','employee','web','start')][string]$Action='start')
$ErrorActionPreference='Stop'
$tp5Root=Split-Path -Parent $PSScriptRoot
$tp5NodeManifest=Join-Path $tp5Root '.cache/node_portable.json'
if(Test-Path -LiteralPath $tp5NodeManifest){
    $tp5NodeInfo=Get-Content -LiteralPath $tp5NodeManifest -Raw | ConvertFrom-Json
    $env:PATH=(Split-Path -Parent (Join-Path $tp5Root $tp5NodeInfo.node))+';'+$env:PATH
}
$env:N8N_USER_FOLDER=Join-Path $tp5Root '.cache/n8n_home'
$env:N8N_LISTEN_ADDRESS='127.0.0.1'
$env:N8N_PORT='5678'
$env:N8N_DIAGNOSTICS_ENABLED='false'
$env:N8N_PERSONALIZATION_ENABLED='false'
$env:N8N_VERSION_NOTIFICATIONS_ENABLED='false'
$env:N8N_TEMPLATES_ENABLED='false'
$env:N8N_COMMUNITY_PACKAGES_ENABLED='false'
$env:GENERIC_TIMEZONE='Africa/Sao_Tome'
$tp5N8n=Join-Path $tp5Root '.cache/n8n_runtime/node_modules/.bin/n8n.cmd'
Push-Location $tp5Root
try {
    if($Action -eq 'prepare'){
        & $tp5N8n import:credentials --input=.cache/n8n_ollama_local.json
        if($LASTEXITCODE -ne 0){throw 'Import de la configuration Ollama échoué.'}
        & $tp5N8n import:workflow --input=n8n/workflow_mcp_agent.json
        if($LASTEXITCODE -ne 0){throw 'Import du workflow échoué.'}
        & $tp5N8n import:workflow --input=.cache/n8n_web_workflow.json
        if($LASTEXITCODE -ne 0){throw 'Import du workflow web échoué.'}
    } elseif($Action -eq 'employee'){
        & $tp5N8n execute --id=tp5McpAgent --rawOutput
    } elseif($Action -eq 'web'){
        & $tp5N8n execute --id=tp5McpAgentWeb --rawOutput
    } else { & $tp5N8n start }
    if($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
} finally {Pop-Location}
