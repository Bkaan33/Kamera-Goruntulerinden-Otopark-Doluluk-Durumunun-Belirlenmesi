@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ====================================================================
echo   OTOPARK DOLULUK AI - KOLAY KURULUM SIHIRBAZI
echo ====================================================================
echo.

:: 1) uv aracini kontrol et (Python kurulu olmasa bile Python 3.11'i otomatik indirir)
set "UV_EXE="
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE (
    for /f "delims=" %%I in ('where uv 2^>nul') do if not defined UV_EXE set "UV_EXE=%%I"
)
if defined UV_EXE goto :uv_ready

echo [1/5] Paket yoneticisi uv indiriliyor - yonetici izni gerekmez...
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"

if not defined UV_EXE (
    echo [HATA] uv kurulamadi. Internet baglantinizi kontrol edip tekrar deneyin.
    pause
    exit /b 1
)

:uv_ready
echo [1/5] uv hazir: %UV_EXE%
echo.

:: 2) Proje ici Python 3.11 sanal ortamini (.venv) olustur
if exist ".venv\Scripts\python.exe" goto :venv_ready
echo [2/5] Python 3.11 sanal ortami olusturuluyor...
"%UV_EXE%" venv --python 3.11 .venv
if errorlevel 1 (
    echo [HATA] Sanal ortam olusturulamadi!
    pause
    exit /b 1
)
goto :step3

:venv_ready
echo [2/5] Mevcut .venv ortami bulundu, korunuyor.

:step3
echo.
:: 3) NVIDIA GPU kontrolu -> CUDA veya CPU PyTorch kurulumu
nvidia-smi >nul 2>&1
if %errorlevel%==0 goto :install_cuda

echo [3/5] NVIDIA GPU bulunamadi. Standart CPU PyTorch kuruluyor...
"%UV_EXE%" pip install --python ".venv\Scripts\python.exe" torch torchvision
goto :check_torch

:install_cuda
echo [3/5] NVIDIA GPU algilandi! CUDA destekli PyTorch kuruluyor...
"%UV_EXE%" pip install --python ".venv\Scripts\python.exe" torch torchvision --index-url https://download.pytorch.org/whl/cu124

:check_torch
if errorlevel 1 (
    echo [HATA] PyTorch kurulumu basarisiz oldu!
    pause
    exit /b 1
)
echo.

:: 4) Diger tum kutuphaneleri kur
echo [4/5] OpenCV, Ultralytics YOLO ve Arayuz kutuphaneleri kuruluyor...
"%UV_EXE%" pip install --python ".venv\Scripts\python.exe" ultralytics opencv-python numpy cvzone pillow scikit-learn customtkinter
if errorlevel 1 (
    echo [HATA] Kutuphane kurulumu basarisiz oldu!
    pause
    exit /b 1
)
echo.

:: 5) Sistem ve model saglik kontrolu
echo [5/5] Kurulum dogrulaniyor...
".venv\Scripts\python.exe" -c "import torch, cv2, ultralytics, customtkinter; print('  Torch:', torch.__version__, '| Cihaz:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| Ultralytics:', ultralytics.__version__, '| GUI:', customtkinter.__version__)"
if errorlevel 1 (
    echo [HATA] Dogrulama basarisiz!
    pause
    exit /b 1
)

if not exist "models\spot_classifier.pt" echo   [Uyari] models\spot_classifier.pt eksik.
if not exist "models\auto_spot_obb.pt" echo   [Uyari] models\auto_spot_obb.pt eksik.

echo.
set /p "SHORTCUT=Masaustune 'Otopark Doluluk AI' kisayolu eklensin mi? (E/H) [E]: "
if /i "%SHORTCUT%"=="" set "SHORTCUT=E"
if /i not "%SHORTCUT%"=="E" goto :skip_shortcut
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s=(New-Object -COM WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\Otopark Doluluk AI.lnk'); $s.TargetPath='%~dp0baslat.bat'; $s.WorkingDirectory='%~dp0'; $s.Description='Otopark Doluluk Analiz Sistemi'; $s.Save()"
echo   Masaustu kisayolu olusturuldu!

:skip_shortcut
echo.
echo ====================================================================
echo   KURULUM BASARIYLA TAMAMLANDI!
echo   Uygulamayi acmak icin 'baslat.bat' dosyasina cift tiklayabilirsiniz.
echo ====================================================================
echo.
set /p "LAUNCH=Uygulama simdi acilsin mi? (E/H) [E]: "
if /i "%LAUNCH%"=="" set "LAUNCH=E"
if /i "%LAUNCH%"=="E" start "" ".venv\Scripts\pythonw.exe" app.py
endlocal
