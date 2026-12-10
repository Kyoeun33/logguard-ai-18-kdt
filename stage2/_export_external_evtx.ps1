param([string]$InputRoot, [string]$Targets, [string]$OutputFile)
$ErrorActionPreference = 'Stop'
$targetRows = Get-Content -LiteralPath $Targets -Raw -Encoding UTF8 | ConvertFrom-Json
$writer = New-Object System.IO.StreamWriter($OutputFile, $false, (New-Object System.Text.UTF8Encoding($false)))
try {
    foreach ($group in ($targetRows | Group-Object technique)) {
        $directory = Join-Path (Join-Path $InputRoot 'ttp_logs') $group.Name
        $ids = @($group.Group.record_id | Sort-Object -Unique)
        $predicate = ($ids | ForEach-Object { 'EventRecordID=' + [long]$_ }) -join ' or '
        foreach ($file in (Get-ChildItem -LiteralPath $directory -Filter '*.evtx')) {
            $readErrors = @()
            $events = @(Get-WinEvent -Path $file.FullName -FilterXPath "*[System[($predicate)]]" -Oldest -ErrorAction SilentlyContinue -ErrorVariable readErrors)
            foreach ($readError in $readErrors) {
                if ($readError.FullyQualifiedErrorId -notmatch 'NoMatchingEventsFound') { throw $readError }
            }
            foreach ($event in $events) {
                $xml = $event.ToXml()
                $row = [ordered]@{ technique=$group.Name; source=$file.FullName; xml=$xml }
                $writer.WriteLine(($row | ConvertTo-Json -Compress -Depth 5))
            }
        }
    }
} finally { $writer.Dispose() }
