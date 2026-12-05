# extract_kit.ps1
Add-Type -AssemblyName System.IO.Compression.FileSystem

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$dataDir = Join-Path $repoRoot "data"
$eocOut = Join-Path $dataDir "kit_extracted_eoc"
$plsOut = Join-Path $dataDir "kit_extracted_pls"
# Update $kitBase to the local folder containing cell_eocv2.zip and cell_plsv2.zip
$kitBase = Join-Path $dataDir "kit_raw_zips"

$targetParams = @(17..20) + @(29..32) + @(41..44) + @(53..56)

Write-Host "Opening cell_eocv2.zip..."
$zipEoc = [System.IO.Compression.ZipFile]::OpenRead("$kitBase\cell_eocv2.zip")
Write-Host "Opening cell_plsv2.zip..."
$zipPls = [System.IO.Compression.ZipFile]::OpenRead("$kitBase\cell_plsv2.zip")

$extractedCount = 0

foreach ($p in $targetParams) {
    $pStr = "P{0:D3}" -f $p
    
    # Extract EOC entries
    $eocMatches = $zipEoc.Entries | Where-Object { $_.Name -like "*$pStr*" }
    foreach ($entry in $eocMatches) {
        $dest = Join-Path $eocOut $entry.Name
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
        $extractedCount++
    }
    
    # Extract PLS entries
    $plsMatches = $zipPls.Entries | Where-Object { $_.Name -like "*$pStr*" }
    foreach ($entry in $plsMatches) {
        $dest = Join-Path $plsOut $entry.Name
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
    }
}

$zipEoc.Dispose()
$zipPls.Dispose()

Write-Host "Successfully extracted $extractedCount EOC files and matching PLS files."
