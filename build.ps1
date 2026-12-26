param(
    [ValidateSet('msvc', 'gcc', 'clangcl', 'all')]
    [string]$Toolchain = 'gcc',
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot

function Find-Tool([string]$Override, [string]$Name, [string]$Hint) {
    if ($Override) {
        if (Test-Path -LiteralPath $Override) { return (Resolve-Path -LiteralPath $Override).Path }
        throw "$Name override not found: $Override"
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Source }
    throw "$Name not found on PATH. $Hint"
}

$CMake = Find-Tool $env:TRELLIS_CMAKE 'cmake.exe' 'Install CMake or set TRELLIS_CMAKE.'

function Find-VcVars {
    if ($env:TRELLIS_VCVARS) {
        if (Test-Path -LiteralPath $env:TRELLIS_VCVARS) { return $env:TRELLIS_VCVARS }
        throw "TRELLIS_VCVARS not found: $env:TRELLIS_VCVARS"
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($LASTEXITCODE -eq 0 -and $install) {
            $candidate = Join-Path $install.Trim() 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    foreach ($year in @('2022', '2019')) {
        foreach ($edition in @('Enterprise', 'Professional', 'Community', 'BuildTools')) {
            $candidate = Join-Path $env:ProgramFiles "Microsoft Visual Studio\$year\$edition\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    throw 'Visual Studio x64 C++ build tools not found. Set TRELLIS_VCVARS to vcvars64.bat.'
}

function Find-ClangDir {
    if ($env:TRELLIS_LLVM_BIN) {
        if (Test-Path -LiteralPath (Join-Path $env:TRELLIS_LLVM_BIN 'clang-cl.exe')) {
            return (Resolve-Path -LiteralPath $env:TRELLIS_LLVM_BIN).Path
        }
        throw "clang-cl.exe not found in TRELLIS_LLVM_BIN: $env:TRELLIS_LLVM_BIN"
    }
    $cmd = Get-Command clang-cl.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return (Split-Path -Parent $cmd.Source) }
    $candidate = Join-Path $env:ProgramFiles 'LLVM\bin'
    if (Test-Path -LiteralPath (Join-Path $candidate 'clang-cl.exe')) { return $candidate }
    throw 'clang-cl.exe not found. Add LLVM to PATH or set TRELLIS_LLVM_BIN.'
}

function Find-MingwDir {
    if ($env:TRELLIS_MINGW_BIN) {
        if (Test-Path -LiteralPath (Join-Path $env:TRELLIS_MINGW_BIN 'g++.exe')) {
            return (Resolve-Path -LiteralPath $env:TRELLIS_MINGW_BIN).Path
        }
        throw "g++.exe not found in TRELLIS_MINGW_BIN: $env:TRELLIS_MINGW_BIN"
    }
    $cmd = Get-Command g++.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return (Split-Path -Parent $cmd.Source) }
    foreach ($candidate in @('C:\msys64\mingw64\bin', 'C:\mingw64\bin')) {
        if (Test-Path -LiteralPath (Join-Path $candidate 'g++.exe')) { return $candidate }
    }
    throw 'MinGW-w64 g++.exe not found. Add it to PATH or set TRELLIS_MINGW_BIN.'
}

function Invoke-Build([string]$tc) {
    $outDir = Join-Path $Root "bin\$tc"
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null

    # Some build tools mishandle '&' in paths. Map the repository to a temporary
    # drive letter while CMake and the compiler run, then remove the mapping.
    $WorkRoot = $Root
    $SubstDrive = $null
    $WorkBuild = $null
    try {
        if ($Root -match '[& ]') {
            foreach ($drive in @('T', 'V', 'W', 'X', 'Y', 'Z')) {
                if (-not (Test-Path -LiteralPath "${drive}:\")) { $SubstDrive = $drive; break }
            }
            if (-not $SubstDrive) { throw 'No free drive letter for a temporary source-path mapping.' }
            $parent = Split-Path -Parent $Root
            $leaf = Split-Path -Leaf $Root
            & subst "${SubstDrive}:" $parent
            if ($LASTEXITCODE -ne 0) { throw "Unable to map ${SubstDrive}: to the repository parent." }
            $WorkRoot = "${SubstDrive}:\$leaf"
        }
        $WorkBuild = Join-Path $WorkRoot "build-$tc"
        if ($Clean -and (Test-Path -LiteralPath $WorkBuild)) {
            Remove-Item -Recurse -Force -LiteralPath $WorkBuild
        }

        if ($tc -eq 'gcc') {
            $Mingw = Find-MingwDir
            $env:PATH = "$Mingw;$env:PATH"
            & $CMake -S $WorkRoot -B $WorkBuild -G 'MinGW Makefiles' `
                -DCMAKE_BUILD_TYPE=Release `
                -DCMAKE_CXX_COMPILER="$Mingw\g++.exe" `
                -DCMAKE_AR="$Mingw\gcc-ar.exe" `
                -DCMAKE_RANLIB="$Mingw\gcc-ranlib.exe" `
                -DCMAKE_MAKE_PROGRAM="$Mingw\mingw32-make.exe"
            if ($LASTEXITCODE -ne 0) { throw 'MinGW GCC configure failed.' }
            & $CMake --build $WorkBuild --parallel
            if ($LASTEXITCODE -ne 0) { throw 'MinGW GCC build failed.' }
            foreach ($name in @('libgomp-1.dll', 'libwinpthread-1.dll')) {
                $dll = Join-Path $Mingw $name
                if (Test-Path -LiteralPath $dll) { Copy-Item -Force -LiteralPath $dll -Destination (Join-Path $outDir $name) }
            }
        } else {
            $Ninja = Find-Tool $env:TRELLIS_NINJA 'ninja.exe' 'Install Ninja or set TRELLIS_NINJA.'
            $Vcvars = Find-VcVars
            New-Item -ItemType Directory -Force -Path $WorkBuild | Out-Null
            $bat = Join-Path $WorkBuild 'configure.cmd'
            if ($tc -eq 'msvc') {
                $lines = @(
                    '@echo off'
                    "call `"$Vcvars`" >nul"
                    'if errorlevel 1 exit /b 1'
                    "`"$CMake`" -S `"$WorkRoot`" -B `"$WorkBuild`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl -DCMAKE_MAKE_PROGRAM=`"$Ninja`""
                    'if errorlevel 1 exit /b 1'
                    "`"$CMake`" --build `"$WorkBuild`" --parallel"
                    'if errorlevel 1 exit /b 1'
                )
            } else {
                $ClangDir = Find-ClangDir
                $lines = @(
                    '@echo off'
                    "call `"$Vcvars`" >nul"
                    'if errorlevel 1 exit /b 1'
                    "set `"PATH=$ClangDir;%PATH%`""
                    "`"$CMake`" -S `"$WorkRoot`" -B `"$WorkBuild`" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_LINKER=lld-link -DCMAKE_AR=`"$ClangDir\llvm-lib.exe`" -DCMAKE_MAKE_PROGRAM=`"$Ninja`""
                    'if errorlevel 1 exit /b 1'
                    "`"$CMake`" --build `"$WorkBuild`" --parallel"
                    'if errorlevel 1 exit /b 1'
                )
            }
            Set-Content -LiteralPath $bat -Encoding ASCII -Value $lines
            & cmd.exe /c $bat
            if ($LASTEXITCODE -ne 0) { throw "$tc build failed." }
            if ($tc -eq 'clangcl') {
                $dll = Join-Path $ClangDir 'libomp.dll'
                if (Test-Path -LiteralPath $dll) { Copy-Item -Force -LiteralPath $dll -Destination (Join-Path $outDir 'libomp.dll') }
            }
        }

        $exe = Join-Path $WorkBuild 'trellis_clean.exe'
        if (-not (Test-Path -LiteralPath $exe)) {
            # Single-config generators normally place the executable in the build root.
            $exe = Get-ChildItem -LiteralPath $WorkBuild -Filter 'trellis_clean.exe' -Recurse -File |
                Select-Object -First 1 -ExpandProperty FullName
        }
        if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { throw "Build produced no trellis_clean.exe for $tc." }
        Copy-Item -Force -LiteralPath $exe -Destination (Join-Path $outDir 'trellis_clean.exe')
        Write-Output "Built $tc -> $(Join-Path $outDir 'trellis_clean.exe')"
    } finally {
        if ($SubstDrive) { & subst "${SubstDrive}:" /D | Out-Null }
    }
}

$toolchains = if ($Toolchain -eq 'all') { @('msvc', 'clangcl', 'gcc') } else { @($Toolchain) }
foreach ($tc in $toolchains) { Invoke-Build $tc }
