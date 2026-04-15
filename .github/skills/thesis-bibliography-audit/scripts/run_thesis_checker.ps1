param(
    [Parameter(Mandatory = $true)]
    [string]$BibPath,

    [Parameter(Mandatory = $true)]
    [string]$ManuscriptPaths,

    [string]$OutputPath = "./reports/thesis-bibliography-audit.md",
    [string]$JsonOutputPath = "./reports/thesis-bibliography-audit.json"
)

$ErrorActionPreference = "Stop"

$paths = $ManuscriptPaths -split "," | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }
if ($paths.Count -eq 0) {
    throw "ManuscriptPaths is empty. Example: ./data/ch4.tex,./data/ch5.tex"
}

$args = @(
    ".github/skills/thesis-bibliography-audit/scripts/thesis_bibliography_checker.py",
    "--bib", $BibPath,
    "--output", $OutputPath,
    "--json-output", $JsonOutputPath,
    "--manuscript"
) + $paths

python @args
