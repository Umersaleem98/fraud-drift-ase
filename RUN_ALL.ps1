$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $python)) {
 py -3.12 -m venv .venv
 & $python -m pip install -r requirements-lock.txt
}
& $python test_invariants.py
if ($LASTEXITCODE -ne 0) {throw 'Validation failed'}
& $python run.py download
if ($LASTEXITCODE -ne 0) {throw 'Dataset download failed'}
& $python run.py train
if ($LASTEXITCODE -ne 0) {throw 'Training failed'}
$env:OMP_NUM_THREADS='1'
& $python stream_experiment.py
if ($LASTEXITCODE -ne 0) {throw 'Streaming pilot failed'}
& $python evaluate.py
if ($LASTEXITCODE -ne 0) {throw 'Saved-metric verification failed'}
& $python export_controlled.py
if ($LASTEXITCODE -ne 0) {throw 'Controlled trace export failed'}
& $python build_paper.py
if ($LASTEXITCODE -ne 0) {throw 'Paper source generation failed'}
Write-Host 'Results are in results/. Compile the LaTeX source in paper/. Read README.md before interpreting timing.'
