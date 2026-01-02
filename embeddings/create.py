"""
סקריפט ליצירת embeddings למסמך
"""
import os
import sys
import argparse
from pathlib import Path
from embeddings.document_loader import DocumentLoader
from embeddings.manager import EmbeddingsManager
from config import DOCUMENTS_DIR, CHUNKING_METHOD


def main(reset_store=False):
    """פונקציה ראשית ליצירת embeddings"""
    
    print("=" * 60)
    print("🚀 יצירת Embeddings למסמכים")
    print("=" * 60)
    print()
    
    # בדיקת תיקיית מסמכים
    if not DOCUMENTS_DIR.exists():
        print(f"❌ תיקיית המסמכים לא קיימת: {DOCUMENTS_DIR}")
        print(f"   יוצר תיקייה...")
        DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
        print(f"   ✅ תיקייה נוצרה")
        print(f"\n   אנא הכנס את המסמך שלך לתיקייה: {DOCUMENTS_DIR}")
        return
    
    # חיפוש קבצים בתיקייה
    pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))
    docx_files = list(DOCUMENTS_DIR.glob("*.docx"))
    txt_files = list(DOCUMENTS_DIR.glob("*.txt"))
    
    all_files = pdf_files + docx_files + txt_files
    
    if not all_files:
        print(f"❌ לא נמצאו מסמכים בתיקייה: {DOCUMENTS_DIR}")
        print(f"\n   אנא הכנס את המסמך שלך לתיקייה זו")
        return
    
    print(f"📁 נמצאו {len(all_files)} קבצים:")
    for i, file in enumerate(all_files, 1):
        print(f"   {i}. {file.name} ({file.stat().st_size / 1024 / 1024:.2f} MB)")
    print()
    
    # אם נדרש איפוס המאגר - מוחק לפני יצירת EmbeddingsManager
    if reset_store:
        print("🔄 מאפס את המאגר הקיים...")
        from config import VECTOR_DB_PATH
        import shutil
        try:
            # מחיקת כל התוכן בתיקיית המאגר
            if VECTOR_DB_PATH.exists():
                for item in os.listdir(VECTOR_DB_PATH):
                    item_path = VECTOR_DB_PATH / item
                    try:
                        if item_path.is_dir():
                            shutil.rmtree(item_path)
                            print(f"   ✅ נמחקה תיקייה: {item}")
                        elif item_path.is_file():
                            os.remove(item_path)
                            print(f"   ✅ נמחק קובץ: {item}")
                    except Exception as delete_error:
                        print(f"   ⚠️  שגיאה במחיקת {item}: {delete_error}")
            print(f"   ✅ המאגר אופס")
        except Exception as e:
            print(f"   ⚠️  שגיאה באיפוס: {e}")
        print()
    
    # אתחול EmbeddingsManager קודם (כדי לקבל embeddings_model ל-semantic chunking)
    embeddings_manager = EmbeddingsManager()
    
    # אתחול DocumentLoader - אם משתמשים ב-semantic chunking, צריך להעביר embeddings_model
    embeddings_model = embeddings_manager.embeddings if CHUNKING_METHOD == "semantic" else None
    loader = DocumentLoader(chunking_method=CHUNKING_METHOD, embeddings_model=embeddings_model)
    
    # עיבוד כל הקבצים
    all_chunks = []
    
    for file_path in all_files:
        try:
            if file_path.suffix.lower() == '.pdf':
                chunks = loader.load_pdf(str(file_path))
            elif file_path.suffix.lower() == '.docx':
                chunks = loader.load_docx(str(file_path))
            elif file_path.suffix.lower() == '.txt':
                chunks = loader.load_txt(str(file_path))
            else:
                print(f"   ⚠️ סוג קובץ לא נתמך: {file_path.suffix}")
                continue
            
            all_chunks.extend(chunks)
            print()
            
        except Exception as e:
            print(f"   ❌ שגיאה בעיבוד {file_path.name}: {e}")
            print()
            continue
    
    if not all_chunks:
        print("❌ לא נוצרו קטעים. בדוק את הקבצים.")
        return
    
    print(f"📊 סה\"כ קטעים לעיבוד: {len(all_chunks)}")
    print()
    
    # הוספה למאגר
    embeddings_manager.add_documents(all_chunks)
    
    print()
    print("=" * 60)
    print("✅ הושלם בהצלחה!")
    print("=" * 60)
    
    # הצגת סטטיסטיקות
    stats = embeddings_manager.get_stats()
    print(f"\n📈 סטטיסטיקות:")
    print(f"   • סה\"כ קטעים במאגר: {stats['total_chunks']}")
    print(f"   • מודל Embeddings: {stats['embedding_model']}")
    print(f"   • שם Collection: {stats['collection_name']}")
    print()
    
    # בדיקת חיפוש (אופציונלי)
    print("🔍 בודק חיפוש...")
    test_query = "מה הנושא המרכזי במסמך?"
    results = embeddings_manager.search_similar(test_query, k=3)
    print(f"   שאלה לדוגמה: '{test_query}'")
    print(f"   נמצאו {len(results)} תוצאות")
    if results:
        print(f"   תוצאה ראשונה (עמוד {results[0]['metadata'].get('page', 'N/A')}):")
        preview = results[0]['content'][:200] + "..."
        print(f"   {preview}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="יצירת embeddings למסמכים")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="מאפס את המאגר הקיים לפני יצירת embeddings חדשים"
    )
    args = parser.parse_args()
    
    try:
        main(reset_store=args.reset)
    except KeyboardInterrupt:
        print("\n\n⚠️ בוטל על ידי המשתמש")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ שגיאה: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

