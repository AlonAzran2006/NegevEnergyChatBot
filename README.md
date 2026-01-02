# Negev Energy ChatBot - RAG System

צ'אטבוט מבוסס AI לשאילתות על מסמכי החברה באמצעות RAG (Retrieval-Augmented Generation).

## 🚀 התקנה

### 1. התקנת תלויות

```bash
pip install -r requirements.txt
```

### 2. הכנת המסמכים

הכנס את המסמכים שלך לתיקייה `documents/`:

- PDF files (`.pdf`)
- Word documents (`.docx`)
- Text files (`.txt`)

### 3. יצירת Embeddings

הרץ את הסקריפט ליצירת embeddings:

```bash
python create_embeddings.py
```

הסקריפט י:

- יטען את כל המסמכים מתיקיית `documents/`
- יחלק אותם לקטעים (chunks)
- ייצור embeddings לכל קטע
- ישמור ב-Vector Database (ChromaDB)

## 📁 מבנה הפרויקט

```
NegevEnergyChatBot/
├── documents/          # הכנס כאן את המסמכים שלך
├── data/
│   └── vector_store/   # מאגר ה-embeddings (נוצר אוטומטית)
├── embeddings/         # כל הקוד הקשור לבניית embeddings
│   ├── __init__.py
│   ├── manager.py      # ניהול embeddings ו-vector database
│   ├── document_loader.py  # טעינת ועיבוד מסמכים
│   └── create.py       # לוגיקה ליצירת embeddings
├── config.py           # הגדרות
├── create_embeddings.py   # סקריפט ליצירת embeddings (נקודת כניסה)
├── requirements.txt
└── README.md
```

## ⚙️ הגדרות

ניתן לשנות הגדרות ב-`config.py`:

- `EMBEDDING_MODEL`: מודל embeddings (ברירת מחדל: תמיכה בעברית)
- `CHUNK_SIZE`: גודל כל chunk (ברירת מחדל: 1000 תווים)
- `CHUNK_OVERLAP`: חפיפה בין chunks (ברירת מחדל: 200 תווים)

## 📝 שימוש

### יצירת Embeddings

```bash
python create_embeddings.py
```

### הוספת מסמכים חדשים

פשוט הכנס את המסמך החדש לתיקייה `documents/` והרץ שוב:

```bash
python create_embeddings.py
```

המסמכים החדשים יתווספו למאגר הקיים (לא יחליף).

## 🔧 מודלים

### Embeddings

ברירת מחדל: `paraphrase-multilingual-MiniLM-L12-v2`

- תמיכה בעברית ואנגלית
- מהיר יחסית
- איכות טובה

אלטרנטיבות (ב-`config.py`):

- `paraphrase-multilingual-mpnet-base-v2` - איכות טובה יותר, איטי יותר
- `all-MiniLM-L6-v2` - אנגלית בלבד, מהיר מאוד

## 📊 מה קורה מאחורי הקלעים?

1. **טעינת מסמכים**: PDF/Word/TXT נטענים ומחולצים
2. **Chunking**: המסמכים מחולקים לקטעים קטנים (1000 תווים)
3. **Embeddings**: כל קטע הופך לוקטור מספרי (384 מימדים)
4. **שמירה**: הוקטורים נשמרים ב-ChromaDB עם metadata

## 🐛 פתרון בעיות

### שגיאת "No module named..."

```bash
pip install -r requirements.txt
```

### המסמך לא נטען

- ודא שהקובץ בתיקייה `documents/`
- בדוק שהפורמט נתמך (PDF, DOCX, TXT)

### שגיאת זיכרון

- הקטן את `CHUNK_SIZE` ב-`config.py`
- עבד על מסמכים קטנים יותר

## 📚 המשך פיתוח

השלבים הבאים:

- [ ] יצירת API (FastAPI)
- [ ] ממשק משתמש (Streamlit/React)
- [ ] אינטגרציה עם LLM (Groq/OpenAI)
- [ ] חיפוש ושאילתות

## 📄 רישיון

פרויקט פנימי
