# Build the optional Win32 CPU backend without replacing the upstream CUDA build.
# Run in an x64 Developer PowerShell after fetching the matching Blood packages.
[CmdletBinding()]
param(
    [string]$Output = 'blood_cpp_cpu.exe',
    [string]$Blood = ''
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitProcess) {
    throw 'Use an x64 Windows Developer PowerShell.'
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE"
    }
}

$git = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
$tar = (Get-Command tar.exe -CommandType Application | Select-Object -First 1).Source
$compiler = if ($Blood) {
    if (Test-Path -LiteralPath $Blood -PathType Leaf) { (Resolve-Path -LiteralPath $Blood).Path }
    else { (Get-Command $Blood -CommandType Application | Select-Object -First 1).Source }
} else { (Get-Command blood.exe -CommandType Application | Select-Object -First 1).Source }
$clang = (Get-Command clang.exe -CommandType Application | Select-Object -First 1).Source
$lld = (Get-Command lld-link.exe -CommandType Application | Select-Object -First 1).Source
foreach ($program in @($git,$tar,$compiler,$clang,$lld)) {
    if (-not [IO.File]::Exists($program)) { throw 'A required preinstalled build executable is missing.' }
}

$rootText = & $git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0 -or -not $rootText) { throw 'Run from a llama.blood Git checkout.' }
$root = [IO.Path]::GetFullPath(($rootText | Select-Object -First 1).Trim())
$previous = Get-Location
$work = $null
$names = @('BLOOD_TOOLCHAIN','BLOOD_TOOLCHAIN_AUTO','BLOOD_OFFLINE','BLOOD_CPU','BLOOD_CC')
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name,'Process') }
try {
    Set-Location -LiteralPath $root
    & $git diff --quiet HEAD -- workspace.blood package.lock src gate0 gate1 server
    if ($LASTEXITCODE -ne 0) {
        throw 'Commit or preserve your tracked source edits first; this optional build uses exact committed HEAD.'
    }
    $head = (& $git rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify source revision.' }
    $pinMatch = [regex]::Match([IO.File]::ReadAllText((Join-Path $root 'workspace.blood')), 'toolchain:\s*"([0-9]+\.[0-9]+\.[0-9]+)"')
    if (-not $pinMatch.Success) { throw 'Cannot identify required Blood version.' }
    $pin = $pinMatch.Groups[1].Value
    $env:BLOOD_TOOLCHAIN = 'local'
    $env:BLOOD_TOOLCHAIN_AUTO = '0'
    $env:BLOOD_OFFLINE = '1'
    $env:BLOOD_CPU = 'x86-64'
    $env:BLOOD_CC = $clang
    $version = (& $compiler --version | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $version -notmatch ('^blood ' + [regex]::Escape($pin) + '(\s|$)')) {
        throw "Installed Blood must match workspace pin $pin. No compiler will be downloaded."
    }

    $destination = if ([IO.Path]::IsPathRooted($Output)) { [IO.Path]::GetFullPath($Output) }
        else { [IO.Path]::GetFullPath((Join-Path $root $Output)) }
    if (Test-Path -LiteralPath $destination) { throw "Output already exists: $destination" }
    if (-not [IO.Directory]::Exists([IO.Path]::GetDirectoryName($destination))) {
        throw 'The output parent directory must exist.'
    }
    $work = Join-Path ([IO.Path]::GetTempPath()) ('llama-blood-cpu-' + [Guid]::NewGuid().ToString('N'))
    $archive = Join-Path $work 'source.tar'
    $stage = Join-Path $work 'source'
    $null = New-Item -ItemType Directory -Path $work
    $null = New-Item -ItemType Directory -Path $stage
    Invoke-Checked $git @('archive','--format=tar','-o',$archive,$head,'--','workspace.blood','package.lock','src','gate0','gate1','server')
    Invoke-Checked $tar @('-xf',$archive,'-C',$stage)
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
