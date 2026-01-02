@echo off
echo ============================================================
echo התקנת PyTorch עם תמיכת CUDA
echo ============================================================
echo.

echo מאפס את PyTorch הנוכחי...
call .venv\Scripts\activate.bat
pip uninstall torch torchvision torchaudio -y

echo.
echo מתקין PyTorch עם CUDA 11.8...
echo (אם יש לך CUDA 12.x, תוכל לשנות ל-cu121 או cu124)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

echo.
echo ============================================================
echo בודק התקנה...
echo ============================================================
python -c "import torch; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('Device name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo.
echo ============================================================
echo הושלם!
echo ============================================================
pause

