# ניתוח בעיית החיפוש - F42

## הבעיה

כאשר מחפשים "F42" או "help me solve F42 fault in BMS", המערכת מחזירה תוצאות מעמודים 160 ו-154, במקום העמוד הנכון - 157.

## הסיבה לבעיה

### 1. **חיפוש סמנטי בלבד**
המערכת משתמשת ב-Semantic Search (חיפוש לפי משמעות) בלבד. כאשר מחפשים "F42", המודל מחפש טקסט דומה סמנטית לשאילתה:
- שאילתה: "help me solve F42 fault in BMS"
- התוצאות מעמודים 160 ו-154 עוסקות בתקלות אחרות (F67-F79, F19-F20)
- הטקסט דומה סמנטית כי הוא עוסק ב-"fault", "BMS", "test failed" וכו'
- התוצאה המדויקת (עמוד 157 עם F42) לא מגיעה בראש כי היא פחות "דומה" סמנטית לשאילתה הכללית

### 2. **חלוקה ל-Chunks**
- המסמך מחולק ל-chunks בגודל 1000 תווים עם חפיפה של 200 תווים
- כאשר יש טבלת תקלות, שורות הטבלה יכולות להיחתך בין chunks שונים
- ה-chunk שמכיל את F42 יכול להיות קטן יחסית או להיות בתוך chunk גדול יותר עם מידע נוסף
- זה גורם ל-F42 להיות פחות בולט ב-embedding של ה-chunk

### 3. **חוסר ב-Keyword Matching**
המערכת לא מבצעת חיפוש מילות מפתח מדויק. מספר התקלה "F42" הוא מזהים ספציפי שצריך להתאים בדיוק, לא רק בדמיון סמנטי.

## פתרונות אפשריים

### פתרון 1: Hybrid Search (מומלץ)
שילוב של Semantic Search עם Keyword Search (BM25):
- Semantic Search למציאת תוכן דומה
- Keyword Search למציאת תוצאות עם "F42" המדויק
- שילוב התוצאות עם re-ranking

### פתרון 2: Re-ranking עם Keyword Boost
לעדכן את הפונקציה `search_similar` כך שתעדיף תוצאות שמכילות את המילות המפתח המדויקות (כמו "F42"):

```python
def search_similar(self, query: str, k: int = 5) -> List[dict]:
    # חיפוש סמנטי רגיל
    results = self.vector_store.similarity_search_with_score(query, k=k*2)  # מחפש יותר תוצאות
    
    # Re-ranking - העדפה לתוצאות עם מילות מפתח מדויקות
    query_keywords = query.upper().split()
    
    for result in results:
        content_upper = result[0].page_content.upper()
        # בונוס לציון אם מכיל מילות מפתח מדויקות
        keyword_bonus = sum(1 for keyword in query_keywords if keyword in content_upper)
        result[1] = result[1] - (keyword_bonus * 0.1)  # הפחתת המרחק = הגדלת הדמיון
    
    # מיון מחדש ולקיחת ה-k הראשונות
    results.sort(key=lambda x: x[1])
    results = results[:k]
    ...
```

### פתרון 3: שיפור Query
כאשר המשתמש מחפש מספר תקלה, להוסיף מילות מפתח ספציפיות:
- במקום "F42" בלבד → "F42 Valve prove leak test fault"
- או להוסיף context: "F42 fault number BMS ETC6000"

### פתרון 4: Metadata Filtering
להוסיף metadata מותאם אישית:
- לחלץ מספרי תקלות (F42, F67 וכו') ולשמור אותם ב-metadata
- לח filtr על metadata לפני/אחרי החיפוש

## המלצה

אני ממליץ ליישם **פתרון 2** (Re-ranking עם Keyword Boost) כי הוא:
- פשוט ליישום
- לא דורש שינוי במבנה המאגר
- משפר משמעותית את הדיוק לחיפוש מספרי תקלות
- לא פוגע בחיפוש סמנטי כללי

