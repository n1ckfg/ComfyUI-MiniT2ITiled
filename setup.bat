@echo off
rem Downloads the Depth Anything 3 model used by MiniT2I Control (depth / normal).
setlocal

set "DIR=%~dp0..\..\models\geometry_estimation"
set "FILE=%DIR%\depth_anything_3_small.safetensors"
set "URL=https://huggingface.co/Comfy-Org/Depth-Anything-3/resolve/main/geometry_estimation/depth_anything_3_small.safetensors"

if exist "%FILE%" (
    echo Already present: %FILE%
    exit /b 0
)

if not exist "%DIR%" mkdir "%DIR%"
curl -L --fail -o "%FILE%.part" "%URL%" || exit /b 1
move /y "%FILE%.part" "%FILE%" >nul || exit /b 1
echo Saved: %FILE%
