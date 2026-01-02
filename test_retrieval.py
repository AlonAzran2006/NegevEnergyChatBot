"""
קובץ טסטים לבדיקת יכולת אחזור המידע
מבצע 10 שאילתות לדוגמה ומציג את התוצאות
"""
import sys
from pathlib import Path

# בדיקת תלויות
try:
    from embeddings.manager import EmbeddingsManager
    from config import VECTOR_DB_PATH, COLLECTION_NAME
except ImportError as e:
    print("❌ שגיאה בייבוא מודולים:")
    print(f"   {e}")
    print("\n💡 אנא התקן את התלויות הנדרשות:")
    print("   pip install -r requirements.txt")
    sys.exit(1)


def print_separator():
    """מדפיס קו הפרדה"""
    print("=" * 80)


def print_result_header(question_num, question):
    """מדפיס כותרת לשאלה"""
    print_separator()
    print(f"❓ שאלה {question_num}: {question}")
    print_separator()


def print_result(result, index):
    """מדפיס תוצאה אחת"""
    print(f"\n📄 תוצאה #{index + 1}:")
    print(f"   📊 ציון דמיון: {result['similarity_score']:.4f}")
    
    metadata = result['metadata']
    source = metadata.get('source', 'לא ידוע')
    page = metadata.get('page', 'N/A')
    
    print(f"   📁 מקור: {source}")
    if page != 'N/A':
        print(f"   📄 עמוד: {page}")
    
    # הצגת התוכן (מוגבל ל-300 תווים)
    content = result['content']
    preview = content[:300] + "..." if len(content) > 300 else content
    print(f"   📝 תוכן:")
    print(f"   {content}")
    print()


def run_tests():
    """מריץ את כל הטסטים"""
    print("\n" + "=" * 80)
    print("🧪 טסטים לבדיקת יכולת אחזור המידע")
    print("=" * 80)
    print()
    
    # אתחול EmbeddingsManager
    print("🔧 מאתחל Embeddings Manager...")
    try:
        manager = EmbeddingsManager()
        stats = manager.get_stats()
        
        # בדיקה אם המאגר ריק
        total_chunks = stats.get('total_chunks', 0)
        if total_chunks == 0 or total_chunks == "לא זמין":
            print("❌ המאגר לא קיים או ריק!")
            print(f"   אנא הרץ קודם: python create_embeddings.py")
            print()
            return
        
        print(f"✅ המאגר נטען בהצלחה!")
        print(f"   📊 סה\"כ קטעים במאגר: {total_chunks}")
        print()
    except Exception as e:
        error_msg = str(e).lower()
        # בדיקה אם זו שגיאה של מאגר ריק או לא קיים
        if ("not found" in error_msg or 
            "does not exist" in error_msg or 
            "empty" in error_msg or
            "no such collection" in error_msg or
            "collection" in error_msg and "not found" in error_msg):
            print("❌ המאגר לא קיים או ריק!")
            print(f"   אנא הרץ קודם: python create_embeddings.py")
        else:
            print(f"❌ שגיאה בטעינת המאגר: {e}")
            import traceback
            traceback.print_exc()
        print()
        return
    
    # רשימת שאלות לבדיקה
    test_questions = [
        "F42",
        "THE MEASURED GAS PRESSURE WAS NOT CORRECT DURING THE GAS VALVE LEAK TEST",
        "כיצד מתקנים את תקלה F42",
        "כיצד מטפלים בתקלה F13",
        "How to fix problem F13"
    ]
    
    print(f"🚀 מתחיל לבדוק {len(test_questions)} שאלות...")
    print()
    
    # הרצת כל השאלות
    for i, question in enumerate(test_questions, 1):
        try:
            print_result_header(i, question)
            
            # חיפוש במאגר
            results = manager.search_similar(question, k=3)
            
            if not results:
                print("   ⚠️ לא נמצאו תוצאות")
            else:
                print(f"   ✅ נמצאו {len(results)} תוצאות:")
                for idx, result in enumerate(results):
                    print_result(result, idx)
            
        except Exception as e:
            print(f"   ❌ שגיאה בשאלה {i}: {e}")
            import traceback
            traceback.print_exc()
        
        print()
    
    # סיכום
    print_separator()
    print("✅ סיום הטסטים")
    print_separator()
    print()


if __name__ == "__main__":
    try:
        run_tests()
    except KeyboardInterrupt:
        print("\n\n⚠️ בוטל על ידי המשתמש")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ שגיאה: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

