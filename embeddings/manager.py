"""
ניהול Embeddings ו-Vector Database
"""
import os
import re
from typing import List, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL, VECTOR_DB_PATH, COLLECTION_NAME, USE_MMR, MMR_LAMBDA
from tqdm import tqdm

# בדיקת זמינות CUDA
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    PYTORCH_VERSION = torch.__version__
    
    if CUDA_AVAILABLE:
        CUDA_DEVICE = f"cuda:{torch.cuda.current_device()}"
        CUDA_DEVICE_NAME = torch.cuda.get_device_name(0)
        CUDA_VERSION = torch.version.cuda
    else:
        CUDA_DEVICE = "cpu"
        CUDA_DEVICE_NAME = None
        CUDA_VERSION = None
except ImportError:
    CUDA_AVAILABLE = False
    CUDA_DEVICE = "cpu"
    CUDA_DEVICE_NAME = None
    CUDA_VERSION = None
    PYTORCH_VERSION = "לא מותקן"


class EmbeddingsManager:
    """מחלקה לניהול embeddings ו-vector database"""
    
    def __init__(self):
        print(f"🔧 מאתחל Embeddings Manager...")
        print(f"   מודל: {EMBEDDING_MODEL}")
        
        # בחירת device (CUDA אם זמין, אחרת CPU)
        self.device = CUDA_DEVICE if CUDA_AVAILABLE else "cpu"
        
        if CUDA_AVAILABLE:
            print(f"   🚀 GPU זמין: {CUDA_DEVICE_NAME}")
            print(f"   📍 Device: {self.device}")
            print(f"   🔥 CUDA Version: {CUDA_VERSION}")
        else:
            print(f"   💻 Device: {self.device} (CPU)")
            # הדפסת אזהרה אם PyTorch הוא CPU-only
            try:
                if "+cpu" in PYTORCH_VERSION:
                    print(f"   ⚠️  PyTorch מותקן בגרסת CPU בלבד ({PYTORCH_VERSION})")
                    print(f"   💡 להתקנת PyTorch עם CUDA, הרץ:")
                    print(f"      pip uninstall torch torchvision torchaudio")
                    print(f"      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
            except:
                pass
        
        # יצירת embeddings function
        # שימוש ב-HuggingFaceEmbeddings של LangChain (עוטף sentence-transformers)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': self.device},
            encode_kwargs={'normalize_embeddings': True}  # נרמול ל-cosine similarity טוב יותר
        )
        
        print(f"   ✅ מודל נטען על {self.device}")
        
        # אתחול ChromaDB
        self._initialize_vector_store()
    
    def _initialize_vector_store(self):
        """מאתחל את ChromaDB"""
        print(f"💾 מאתחל Vector Database...")
        print(f"   נתיב: {VECTOR_DB_PATH}")
        
        # בדיקה אם יש קבצים במאגר (ChromaDB משתמש ב-SQLite או תיקיות עם UUID)
        sqlite_file = VECTOR_DB_PATH / "chroma.sqlite3"
        has_existing_data = sqlite_file.exists() or any(
            (VECTOR_DB_PATH / item).is_dir() 
            for item in os.listdir(VECTOR_DB_PATH) 
            if item != "chroma.sqlite3"
        )
        
        if has_existing_data:
            print(f"   ℹ️ נמצא מאגר קיים, מנסה לטעון...")
            try:
                self.vector_store = Chroma(
                    collection_name=COLLECTION_NAME,
                    embedding_function=self.embeddings,
                    persist_directory=str(VECTOR_DB_PATH)
                )
                # בדיקת מספר המסמכים הקיימים
                try:
                    count = self.vector_store._collection.count()
                    if count > 0:
                        print(f"   ✅ נטען מאגר קיים עם {count} מסמכים")
                    else:
                        print(f"   ⚠️  המאגר קיים אבל ריק")
                except Exception as count_error:
                    # אם יש שגיאה בבדיקת count, המאגר כנראה ריק או פגום
                    print(f"   ⚠️  לא ניתן לבדוק את מספר המסמכים: {count_error}")
                    print(f"   המאגר כנראה ריק")
            except (RuntimeError, Exception) as e:
                # אם יש שגיאה בטעינת המאגר (למשל index פגום)
                error_msg = str(e).lower()
                if "cannot open header file" in error_msg or "corrupt" in error_msg or "index" in error_msg:
                    print(f"   ⚠️  המאגר הקיים פגום או לא תואם")
                    print(f"   🗑️  מוחק מאגר ישן ויוצר חדש...")
                    try:
                        # מחיקת כל התוכן בתיקייה
                        import shutil
                        for item in os.listdir(VECTOR_DB_PATH):
                            item_path = VECTOR_DB_PATH / item
                            if item_path.is_dir():
                                shutil.rmtree(item_path)
                            elif item_path.is_file():
                                os.remove(item_path)
                        print(f"   ✅ מאגר ישן נמחק")
                    except Exception as delete_error:
                        print(f"   ⚠️  שגיאה במחיקת מאגר ישן: {delete_error}")
                
                # יצירת מאגר חדש
                print(f"   📝 יוצר מאגר חדש")
                self.vector_store = Chroma(
                    collection_name=COLLECTION_NAME,
                    embedding_function=self.embeddings,
                    persist_directory=str(VECTOR_DB_PATH)
                )
        else:
            print(f"   📝 יוצר מאגר חדש")
            self.vector_store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=str(VECTOR_DB_PATH)
            )
    
    def add_documents(self, documents: List[Document], show_progress: bool = True):
        """
        מוסיף מסמכים למאגר ה-embeddings
        
        Args:
            documents: רשימת Document objects
            show_progress: האם להציג התקדמות
        """
        if not documents:
            print("   ⚠️ אין מסמכים להוסיף")
            return
        
        print(f"\n📊 מוסיף {len(documents)} קטעים למאגר...")
        print(f"   זה עלול לקחת כמה דקות...")
        
        try:
            # הוספה למאגר עם progress bar
            if show_progress:
                # ChromaDB יוצר embeddings אוטומטית
                self.vector_store.add_documents(documents)
            else:
                self.vector_store.add_documents(documents)
            
            # שמירה (אוטומטית ב-Chroma 0.4.x+)
            
            print(f"   ✅ {len(documents)} קטעים נוספו בהצלחה!")
            
            # בדיקת מספר כולל
            try:
                total_count = self.vector_store._collection.count()
                print(f"   📈 סה\"כ במאגר: {total_count} קטעים")
            except:
                pass
        except RuntimeError as e:
            error_msg = str(e).lower()
            if "cannot open header file" in error_msg or "corrupt" in error_msg:
                print(f"   ❌ שגיאה: המאגר פגום")
                print(f"   🔄 מנסה לאפס את המאגר...")
                try:
                    self.reset_vector_store()
                    print(f"   🔄 מנסה שוב להוסיף מסמכים...")
                    self.vector_store.add_documents(documents)
                    print(f"   ✅ {len(documents)} קטעים נוספו בהצלחה לאחר איפוס!")
                except Exception as retry_error:
                    print(f"   ❌ שגיאה גם לאחר איפוס: {retry_error}")
                    raise
            else:
                raise
    
    def reset_vector_store(self):
        """מאפס את המאגר - מוחק את כל הנתונים ויוצר מאגר חדש"""
        print(f"🔄 מאפס את המאגר...")
        try:
            import shutil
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
            
            # יצירת מאגר חדש
            self._initialize_vector_store()
            print(f"   ✅ המאגר אופס בהצלחה")
        except Exception as e:
            print(f"   ❌ שגיאה באיפוס המאגר: {e}")
            raise
    
    def get_vector_store(self):
        """מחזיר את ה-vector store"""
        return self.vector_store
    
    def search_similar(self, query: str, k: int = 5, use_mmr: Optional[bool] = None, mmr_lambda: Optional[float] = None) -> List[dict]:
        """
        מחפש קטעים דומים לשאלה
        
        Args:
            query: שאלה לחיפוש
            k: מספר תוצאות
            use_mmr: האם להשתמש ב-MMR (אם None, משתמש ב-USE_MMR מ-config)
            mmr_lambda: ערך lambda ל-MMR (0.0 = מגוון מקסימלי, 1.0 = רלוונטיות מקסימלית)
                       אם None, משתמש ב-MMR_LAMBDA מ-config
            
        Returns:
            רשימת dictionaries עם תוצאות
        """
        if use_mmr is None:
            use_mmr = USE_MMR
        if mmr_lambda is None:
            mmr_lambda = MMR_LAMBDA
        
        # חיפוש עם MMR או similarity search רגיל
        if use_mmr:
            # MMR search - מונע תוצאות דומות מדי ומגוון יותר
            initial_k = min(k * 3, 20)  # מחפש יותר תוצאות ל-MMR
            try:
                # MMR search מחזיר רק documents ללא scores
                mmr_docs = self.vector_store.max_marginal_relevance_search(
                    query, 
                    k=k, 
                    fetch_k=initial_k,
                    lambda_mult=mmr_lambda
                )
                # כדי לקבל scores, נשתמש ב-similarity_search_with_score על התוצאות
                # ניצור mapping של page_content ל-score מתוצאות similarity search רגיל
                all_results = self.vector_store.similarity_search_with_score(query, k=initial_k)
                content_to_score = {doc.page_content: score for doc, score in all_results}
                # יצירת results עם scores (אם לא נמצא score, נשתמש ב-1.0 כ-default)
                results = [(doc, content_to_score.get(doc.page_content, 1.0)) for doc in mmr_docs]
            except Exception as e:
                print(f"   ⚠️ שגיאה ב-MMR search: {e}, נופל ל-similarity search רגיל")
                initial_k = min(k * 3, 20)
                results = self.vector_store.similarity_search_with_score(query, k=initial_k)
        else:
            # similarity search רגיל
            initial_k = min(k * 3, 20)  # מחפש עד 3x יותר תוצאות או 20, מה שקטן יותר
            results = self.vector_store.similarity_search_with_score(query, k=initial_k)
        
        # חילוץ מילות מפתח מדויקות מהשאילתה (מספרי תקלות, מונחים טכניים)
        query_upper = query.upper()
        # חילוץ מספרי תקלות (F42, F19, וכו')
        fault_numbers = re.findall(r'F\d+', query_upper)
        # חילוץ מילות מפתח חשובות (מעל 3 תווים, לא stop words)
        keywords = [word for word in query_upper.split() if len(word) >= 3]
        # הוספת מספרי תקלות למילות המפתח
        all_keywords = set(keywords + fault_numbers)
        
        # Re-ranking: העדפה לתוצאות שמכילות מילות מפתח מדויקות
        scored_results = []
        for doc, score in results:
            content_upper = doc.page_content.upper()
            
            # ספירת התאמות מילות מפתח
            keyword_matches = sum(1 for keyword in all_keywords if keyword in content_upper)
            
            # בונוס מיוחד למספרי תקלות (F42, F19 וכו')
            fault_number_bonus = 0
            for fault_num in fault_numbers:
                if fault_num in content_upper:
                    fault_number_bonus += 2  # בונוס כפול למספרי תקלות מדויקים
            
            # חישוב בונוס כולל (הפחתת המרחק = הגדלת הדמיון)
            # score הוא distance, אז הפחתה = שיפור
            keyword_bonus = (keyword_matches * 0.05) + (fault_number_bonus * 0.1)
            adjusted_score = score - keyword_bonus
            
            scored_results.append((doc, adjusted_score, score, keyword_matches))
        
        # מיון לפי הציון המשופר
        scored_results.sort(key=lambda x: x[1])
        
        # לקיחת ה-k הראשונות
        top_results = scored_results[:k]
        
        # עיצוב התוצאות
        formatted_results = []
        for doc, adjusted_score, original_score, keyword_matches in top_results:
            formatted_results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": float(original_score)  # מחזיר את הציון המקורי לצפייה
            })
        
        return formatted_results
    
    def get_stats(self) -> dict:
        """מחזיר סטטיסטיקות על המאגר"""
        try:
            count = self.vector_store._collection.count()
            return {
                "total_chunks": count,
                "collection_name": COLLECTION_NAME,
                "embedding_model": EMBEDDING_MODEL,
                "device": self.device,
                "cuda_available": CUDA_AVAILABLE,
                "cuda_device_name": CUDA_DEVICE_NAME if CUDA_AVAILABLE else None
            }
        except:
            return {
                "total_chunks": "לא זמין",
                "collection_name": COLLECTION_NAME,
                "embedding_model": EMBEDDING_MODEL,
                "device": self.device,
                "cuda_available": CUDA_AVAILABLE,
                "cuda_device_name": CUDA_DEVICE_NAME if CUDA_AVAILABLE else None
            }

