# התקנת PyTorch עם תמיכת CUDA

## הבעיה

אם אתה רואה את ההודעה `💻 Device: cpu (CPU)`, זה אומר ש-PyTorch מותקן בגרסת CPU בלבד ולא יכול להשתמש ב-GPU שלך.

## פתרון מהיר

### שיטה 1: שימוש בסקריפט (מומלץ)

הרץ את הקובץ `install_cuda_pytorch.bat` מהתיקייה הראשית של הפרויקט.

### שיטה 2: התקנה ידנית

1. הפעל את הסביבה הווירטואלית:

   ```bash
   .venv\Scripts\activate
   ```

2. הסר את PyTorch הקיים:

   ```bash
   pip uninstall torch torchvision torchaudio -y
   ```

3. התקן PyTorch עם תמיכת CUDA 11.8:

   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

   **הערה**: אם ה-GPU שלך דורש גרסת CUDA אחרת (למשל 12.1), תוכל למצוא את הפקודות המתאימות ב: https://pytorch.org/get-started/locally/

## אימות ההתקנה

הרץ את הפקודה הבאה כדי לוודא ש-CUDA מזוהה:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

אם הכל תקין, אתה אמור לראות:

- `CUDA available: True`
- שם ה-GPU שלך

## בעיות נפוצות

### CUDA עדיין לא מזוהה אחרי ההתקנה

1. ודא שיש לך NVIDIA GPU
2. ודא שה-NVIDIA drivers מותקנים ומעודכנים
3. ודא שגרסת CUDA שתואמת ל-PyTorch מותקנת במחשב

### שגיאת התקנה

אם אתה מקבל שגיאה בהתקנה, נסה:

1. לוודא שהסביבה הווירטואלית פעילה
2. לוודא שיש חיבור לאינטרנט
3. לנסות גרסת CUDA אחרת (cu121, cu124 וכו')
