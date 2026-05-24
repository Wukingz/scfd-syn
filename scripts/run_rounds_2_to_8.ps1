$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Invoke-Scfd {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]] $CliArgs
    )

    & python -m scfd_syn.cli.main @CliArgs
    if ($LASTEXITCODE -ne 0) {
        throw "SCFD-Syn command failed: python -m scfd_syn.cli.main $($CliArgs -join ' ')"
    }
}

# Round 6 - jruby
Invoke-Scfd select-candidates --round-index 6 --release jruby-1.1 --project-profile jruby --normalized-dir artifacts/normalized --cache-dir artifacts/ast_cache --output-dir artifacts/candidates_jruby --selection-mode topk_ast --shallow-top-k 3000
Invoke-Scfd build-templates --round-index 6 --candidates-dir artifacts/candidates_jruby --output-dir artifacts/templates_jruby
Invoke-Scfd run-generation --round-index 6 --templates-dir artifacts/templates_jruby --output-dir artifacts/generation_jruby --limit 500 --project-profile jruby


# Round 7 - lucene
Invoke-Scfd select-candidates --round-index 7 --release lucene-2.3.0 --project-profile lucene --normalized-dir artifacts/normalized --cache-dir artifacts/ast_cache --output-dir artifacts/candidates_lucene --selection-mode topk_ast --shallow-top-k 3000
Invoke-Scfd build-templates --round-index 7 --candidates-dir artifacts/candidates_lucene --output-dir artifacts/templates_lucene
Invoke-Scfd run-generation --round-index 7 --templates-dir artifacts/templates_lucene --output-dir artifacts/generation_lucene --limit 500 --project-profile lucene


# Round 8 - wicket
Invoke-Scfd select-candidates --round-index 8 --release wicket-1.3.0-beta2 --project-profile wicket --normalized-dir artifacts/normalized --cache-dir artifacts/ast_cache --output-dir artifacts/candidates_wicket --selection-mode topk_ast --shallow-top-k 3000
Invoke-Scfd build-templates --round-index 8 --candidates-dir artifacts/candidates_wicket --output-dir artifacts/templates_wicket
Invoke-Scfd run-generation --round-index 8 --templates-dir artifacts/templates_wicket --output-dir artifacts/generation_wicket --limit 500 --project-profile wicket

