# run_evals_noite.ps1 — Roda as colunas 1 e 3 dos evals com juiz qwen2.5:7b e temperature=0
# Executar antes de dormir: cd C:\Users\Bruno Amorim\rag-politicas-rh ; .\scripts\run_evals_noite.ps1
#
# Pré-requisitos:
#   - Ollama rodando com qwen2.5:3b e qwen2.5:7b carregados
#   - .venv ativada (ou rodar com o Python do .venv diretamente)
#   - Estar na branch issue-8-calibrate (tem REFUSE_SCORE + juiz separado)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root  = Split-Path $PSScriptRoot -Parent
$Py    = "$Root\.venv\Scripts\python.exe"
$Mod   = "rag_rh.evals.run"
$Base  = "http://localhost:11434/v1"
$Key   = "ollama"
$Emb   = "nomic-embed-text"

# Variáveis de ambiente comuns
$env:LLM_PROVIDER    = "openai"
$env:LLM_BASE_URL    = $Base
$env:LLM_API_KEY     = $Key
$env:EMBEDDING_MODEL = $Emb
$env:DEBUG_ENABLED   = "false"   # desabilitar debug para evals noturnos (mais rápido)

function Run-Eval {
    param(
        [string]$Label,
        [string]$Model,
        [string]$JudgeModel,
        [string]$MinScore,
        [string]$RefuseScore
    )
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "Iniciando: $Label" -ForegroundColor Cyan
    Write-Host "  model=$Model | judge=$JudgeModel" -ForegroundColor Gray
    Write-Host "  MIN_SCORE=$MinScore | REFUSE_SCORE=$RefuseScore" -ForegroundColor Gray
    Write-Host "  $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Gray
    Write-Host "========================================" -ForegroundColor Cyan

    $env:LLM_MODEL    = $Model
    $env:MIN_SCORE    = $MinScore
    $env:REFUSE_SCORE = $RefuseScore

    & $Py -m $Mod `
        --provider real `
        --model $Model `
        --judge-model $JudgeModel `
        --label $Label

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO no eval '$Label' (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "Concluído: $Label — $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Green
}

Push-Location $Root
try {
    # Confirmar branch
    $branch = & git rev-parse --abbrev-ref HEAD
    if ($branch -ne "issue-8-calibrate") {
        Write-Warning "Branch atual: $branch (esperado: issue-8-calibrate). Continuar mesmo assim? [s/N]"
        $resp = Read-Host
        if ($resp -notmatch '^[sS]$') { exit 1 }
    }

    # Coluna 1 — MIN_SCORE=0.35 (sem REFUSE_SCORE separado; usar valor alto para não recusar nada)
    Run-Eval `
        -Label      "col1-t0-judge7b" `
        -Model      "qwen2.5:3b" `
        -JudgeModel "qwen2.5:7b" `
        -MinScore   "0.35" `
        -RefuseScore "0.0"   # 0.0 = sem recusa por score (mesma lógica original)

    # Coluna 3 — REFUSE_SCORE=0.68 + MIN_SCORE=0.35
    Run-Eval `
        -Label      "col3-refuse068-min035-t0-judge7b" `
        -Model      "qwen2.5:3b" `
        -JudgeModel "qwen2.5:7b" `
        -MinScore   "0.35" `
        -RefuseScore "0.68"

    Write-Host ""
    Write-Host "Todos os evals concluídos. Relatórios em: $Root\reports\" -ForegroundColor Green
    Write-Host "Arquivos gerados:" -ForegroundColor Green
    Get-ChildItem "$Root\reports\*col1-t0*","$Root\reports\*col3-refuse*" -ErrorAction SilentlyContinue |
        Select-Object Name, LastWriteTime | Format-Table -AutoSize
}
finally {
    Pop-Location
}
