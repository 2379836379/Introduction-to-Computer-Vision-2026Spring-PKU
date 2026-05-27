git ls-files | ForEach-Object {
    [PSCustomObject]@{
        File = $_
        SizeMB = [math]::Round((Get-Item $_).Length / 1MB, 2)
    }
} | Sort-Object SizeMB -Descending | Select-Object -First 5 | Format-Table -AutoSize