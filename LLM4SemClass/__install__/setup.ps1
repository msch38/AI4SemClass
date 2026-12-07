try {
  $scriptPath = split-path -parent $MyInvocation.MyCommand.Definition
  cd "$scriptPath\.."

  Write-Host "`nRichte die virtuelle Umgebung fuer Python ein..."
  python -m venv .\venv
  .\venv\Scripts\Activate.ps1

  Write-Host "`nInstalliere Python-Pakete..."
  pip install --upgrade pip setuptools wheel
  pip install -r "$scriptPath\requirements.txt"

  Write-Host "`nAlles OK - Sie koennen loslegen :)`n"
} catch {
  Write-Error "`n`nFehler:`n$_"
  exit $LASTEXITCODE
}