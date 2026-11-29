$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv-modern\Scripts\python.exe')) {
    py -3.12 -m venv .venv-modern
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create Python environment' }
}
& '.\.venv-modern\Scripts\python.exe' -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'Unable to install PyTorch' }
& '.\.venv-modern\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Unable to install dependencies' }
& '.\.venv-modern\Scripts\python.exe' prepare_models.py
if ($LASTEXITCODE -ne 0) { throw 'Unable to download models' }
& '.\.venv-modern\Scripts\python.exe' make_samples.py
if ($LASTEXITCODE -ne 0) { throw 'Unable to create samples' }

# Keep Tcl/Tk libraries beside the environment for paths with non-ASCII names.
& .\.venv-modern\Scripts\python.exe -c "import pathlib, shutil, sys; source=pathlib.Path(sys.base_prefix)/'tcl'; shutil.copytree(source, pathlib.Path(sys.prefix)/'tcl', dirs_exist_ok=True)"
if ($LASTEXITCODE -ne 0) { throw 'Unable to prepare Tcl/Tk' }
