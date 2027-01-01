#requires -Version 7.0
# Build the optional Win32 CPU backend without replacing the upstream CUDA build.
# Run in an x64 Developer PowerShell after fetching the matching Blood packages.
[CmdletBinding()]
param(
    [string]$Output = 'blood_cpp_cpu.exe',
    [string]$Blood = ''
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT' -or [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne [Runtime.InteropServices.Architecture]::X64 -or
    [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne [Runtime.InteropServices.Architecture]::X64) {
    throw 'Use an x64 Windows Developer PowerShell.'
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

$git = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
$compiler = if ($Blood) {
    if (Test-Path -LiteralPath $Blood -PathType Leaf) { (Resolve-Path -LiteralPath $Blood).Path }
    else { (Get-Command $Blood -CommandType Application | Select-Object -First 1).Source }
} else { (Get-Command blood.exe -CommandType Application | Select-Object -First 1).Source }
$clang = (Get-Command clang.exe -CommandType Application | Select-Object -First 1).Source
$clangDir = Split-Path -Parent $clang
$lld = Join-Path $clangDir 'lld-link.exe'
foreach ($program in @($git,$compiler,$clang,$lld)) {
    if (-not [IO.File]::Exists($program)) { throw 'A required preinstalled build executable is missing.' }
}

$rootText = & $git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0 -or -not $rootText) { throw 'Run from a llama.blood Git checkout.' }
$root = [IO.Path]::GetFullPath(($rootText | Select-Object -First 1).Trim())
$previous = Get-Location
$work = $null
$names = @('BLOOD_TOOLCHAIN','BLOOD_TOOLCHAIN_AUTO','BLOOD_OFFLINE','BLOOD_CPU','BLOOD_CC','PATH')
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name,'Process') }
try {
    Set-Location -LiteralPath $root
    & $git diff --quiet HEAD -- workspace.blood package.lock cli src gate0 gate1 server tools/build_windows_cpu.ps1
    if ($LASTEXITCODE -ne 0) {
        throw 'Commit or preserve your tracked source edits first; this optional build uses exact committed HEAD.'
    }
    $head = (& $git rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify source revision.' }
    $env:BLOOD_TOOLCHAIN = 'local'
    $env:BLOOD_TOOLCHAIN_AUTO = '0'
    $env:BLOOD_OFFLINE = '1'
    $env:BLOOD_CPU = 'x86-64'
    $env:BLOOD_CC = $clang
    $env:PATH = "$clangDir;$env:PATH"

    # A local ordinary file path only: no device, stream or drive-relative aliases.
    if ($Output -match '^[\\/]{1,2}' -or $Output -match '^[A-Za-z]:(?![\\/])' -or
        ($Output -replace '^[A-Za-z]:[\\/]','') -match '[:<>|"*?\x00-\x1f]') {
        throw 'Use an ordinary local output path, not a device, stream, UNC or drive-relative path.'
    }
    $device = '^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])$'
    foreach ($part in (($Output -replace '^[A-Za-z]:[\\/]','') -split '[\\/]')) {
        if ($part -in @('.','..')) { continue }
        if (-not $part -or $part -match '[ .]$' -or $part.Split('.')[0].TrimEnd() -match $device) {
            throw 'Reserved or ambiguous output path component.'
        }
    }
    $destination = if ([IO.Path]::IsPathRooted($Output)) { [IO.Path]::GetFullPath($Output) }
        else { [IO.Path]::GetFullPath((Join-Path $root $Output)) }
    if ($destination -notmatch '^[A-Za-z]:[\\/]') { throw 'Output must be on a local drive.' }
    if ([IO.DriveInfo]::new([IO.Path]::GetPathRoot($destination)).DriveType -eq [IO.DriveType]::Network) { throw 'Mapped network output drives are unsupported.' }
    if ([IO.Path]::GetExtension($destination) -ne '.exe') { throw 'Output must have an .exe extension.' }
    if (Test-Path -LiteralPath $destination) { throw "Output already exists: $destination" }
    $parent = [IO.DirectoryInfo]::new([IO.Path]::GetDirectoryName($destination))
    if (-not $parent.Exists) { throw 'The output parent directory must exist.' }
    foreach ($part in ($destination.Substring(3) -split '[\\/]')) {
        if ($part -match '[ .]$' -or $part.Split('.')[0].TrimEnd() -match $device) {
            throw 'Reserved or ambiguous output path component.'
        }
    }
    while ($parent) {
        if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Output ancestor is a reparse point; choose an ordinary local directory.' }
        $parent = $parent.Parent
    }

    # Git tree paths are ASCII here. Reject links, special files, aliasing path
    # components and future archive-unsafe names before extracting.
    $sourcePaths = @('workspace.blood','package.lock','cli','src','gate0','gate1','server')
    $rows = & $git ls-tree -r --full-tree $head -- @sourcePaths
    if ($LASTEXITCODE -ne 0 -or -not $rows) { throw 'Cannot enumerate committed source paths.' }
    $files = @{}
    $paths = [Collections.Generic.Dictionary[string,string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($row in $rows) {
        if ($row -notmatch '^100(644|755) blob ([a-f0-9]{40})\t([A-Za-z0-9_./-]+)$') {
            throw 'Archive contains a nonordinary source entry or unsupported path.'
        }
        $fileHash = $Matches[2]; $fileName = $Matches[3]
        $prefix = ''
        foreach ($part in $fileName.Split('/')) {
            if (-not $part -or $part -in @('.','..') -or $part.EndsWith('.') -or
                $part.Split('.')[0] -match '^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$') {
                throw 'Archive contains a reserved or traversal path.'
            }
            $prefix = if ($prefix) { "$prefix/$part" } else { $part }
            if ($paths.ContainsKey($prefix) -and $paths[$prefix] -cne $prefix) { throw 'Archive contains a case-folding path collision.' }
            $paths[$prefix] = $prefix
        }
        if ($files.ContainsKey($fileName)) { throw 'Archive source path collision.' }
        $files[$fileName] = $fileHash
    }
    $work = Join-Path ([IO.Path]::GetTempPath()) ('llama blood CPU-' + [Guid]::NewGuid().ToString('N'))
    $archive = Join-Path $work 'source.zip'
    $stage = Join-Path $work 'source'
    $null = New-Item -ItemType Directory -Path $work
    $null = New-Item -ItemType Directory -Path $stage
    Invoke-Checked $git (@('archive','--format=zip','-o',$archive,$head,'--') + $sourcePaths)
    if (-not [IO.File]::Exists($archive)) { throw 'Git did not create the source archive.' }
    # .NET handles Unicode Windows temp paths; inbox tar.exe does not consistently do so.
    [IO.Compression.ZipFile]::ExtractToDirectory($archive,$stage)
    $actualFiles = @(Get-ChildItem -LiteralPath $stage -File -Force -Recurse)
    if ($actualFiles.Count -ne $files.Count) { throw 'Archive membership differs from committed source.' }
    foreach ($fileName in $files.Keys) {
        $filePath = Join-Path $stage $fileName
        if (-not [IO.File]::Exists($filePath)) { throw 'Archived source missing.' }
        $hash = & $git hash-object --no-filters $filePath
        if ($LASTEXITCODE -ne 0 -or $hash -ne $files[$fileName]) { throw "Archived source changed: $fileName" }
    }
    $lock = Join-Path $stage 'package.lock'
    $lockHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $lock).Hash
    $pinMatch = [regex]::Match([IO.File]::ReadAllText((Join-Path $stage 'workspace.blood')), 'toolchain:\s*"([0-9]+\.[0-9]+\.[0-9]+)"')
    if (-not $pinMatch.Success -or $pinMatch.Groups[1].Value -ne '0.0.30') { throw 'This optional entrypoint currently requires the upstream Blood 0.0.30 pin.' }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $compiler).Hash -ne 'b140ce823490fffd26022b20d885490147b599a667d5eb3be40050dd8a7fad71') {
        throw 'The official native Windows x64 Blood 0.0.30 executable hash does not match.'
    }
    $version = (& $compiler --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $version -cne 'blood 0.0.30 (#29ac5249, store vintage #0a10e4f8)') {
        throw 'Use the official native Windows x64 Blood 0.0.30 executable. No compiler will be downloaded.'
    }
    if (-not [IO.File]::Exists((Join-Path $stage 'src\win_bridge.c'))) { throw 'The optional CPU source is absent.' }
    $manifest = Join-Path $stage 'src\package.blood'
    $old = [IO.File]::ReadAllText($manifest)
    $from = "windows: Link {`n            c_sources: [`"cuda_bridge.c`"]"
    $to = "windows: Link {`n            c_sources: [`"win_bridge.c`"]"
    if ([regex]::Matches($old, [regex]::Escape($from)).Count -ne 1) {
        throw 'The committed Windows Link stanza changed; review the optional CPU overlay before building.'
    }
    [IO.File]::WriteAllText($manifest, $old.Replace($from,$to), [System.Text.UTF8Encoding]::new($false))
    $linkHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifest).Hash.ToLowerInvariant()
    Write-Host "Optional CPU build of $head with $version; detached manifest SHA256 $linkHash."
    Set-Location -LiteralPath $stage
    $db = Join-Path $work 'db'
    $built = Join-Path $work 'blood_cpp_cpu.exe'
    # Packages must already be present from blood pkg fetch; frozen/offline cannot fetch or re-lock.
    Invoke-Checked $compiler @('--db',$db,'--frozen','check')
    Invoke-Checked $compiler @('--db',$db,'--frozen','build','bcpp.main','--release','-o',$built)
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $lock).Hash -ne $lockHash) { throw 'Frozen build changed the archived package lock.' }
    $bytes = [IO.File]::ReadAllBytes($built)
    if ($bytes.Length -lt 64 -or $bytes[0] -ne 0x4d -or $bytes[1] -ne 0x5a) { throw 'Built file is not a PE executable.' }
    $offset = [BitConverter]::ToInt32($bytes,60)
    if ($offset -lt 64 -or $offset -gt ($bytes.Length - 26) -or
        [BitConverter]::ToUInt32($bytes,$offset) -ne 0x00004550 -or
        [BitConverter]::ToUInt16($bytes,($offset + 4)) -ne 0x8664 -or
        [BitConverter]::ToUInt16($bytes,($offset + 24)) -ne 0x20b) {
        throw 'Built file is not an AMD64 PE32+ executable.'
    }
    [IO.File]::Copy($built,$destination,$false)
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $destination).Hash.ToLowerInvariant()
    Write-Host "CPU executable: $destination"
    Write-Host "CPU executable SHA256: $hash"
} finally {
    Set-Location -LiteralPath $previous.Path
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
    if ($work -and (Test-Path -LiteralPath $work)) { Remove-Item -LiteralPath $work -Recurse -Force }
}
