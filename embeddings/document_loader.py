"""
טעינת ועיבוד מסמכים
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter, TextSplitter
from langchain_core.documents import Document
from config import CHUNK_SIZE, CHUNK_OVERLAP, SEMANTIC_CHUNK_THRESHOLD, CHUNKING_METHOD
from langchain_experimental.text_splitter import SemanticChunker

# טעינת pdfplumber במקום PyPDF2
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    try:
        from PyPDF2 import PdfReader
        print("⚠️ pdfplumber לא מותקן, משתמש ב-PyPDF2. התקן: pip install pdfplumber")
    except ImportError:
        raise ImportError("נדרש pdfplumber או PyPDF2. התקן: pip install pdfplumber")


class SentenceAwareTextSplitter(TextSplitter):
    """
    Text splitter שמכבד גבולות משפטים ולא חותך משפטים באמצע
    תומך בעברית ואנגלית
    """
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        # דפוס לזיהוי סוף משפט (תומך בעברית ואנגלית)
        # מחפש: . ! ? ואחריהם רווח(ים) ואות גדולה (אנגלית) או אות עברית
        self.sentence_end_pattern = re.compile(
            r'[.!?]+["\')]*\s+'
        )
    
    def split_text(self, text: str) -> List[str]:
        """מחלק טקסט לקטעים תוך שמירה על גבולות משפטים"""
        # שלב 1: חלוקה למשפטים
        sentences = self._split_into_sentences(text)
        
        if not sentences:
            return [text]
        
        # שלב 2: קיבוץ משפטים לקטעים לפי CHUNK_SIZE
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            sentence_length = len(sentence)
            
            # אם המשפט לבדו גדול מ-CHUNK_SIZE, צריך לחתוך אותו
            # אבל נשתדל להימנע מזה
            if sentence_length > self._chunk_size:
                # אם יש chunk נוכחי, שמור אותו
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = []
                    current_length = 0
                
                # חיתוך המשפט הארוך (אבל רק אם באמת צריך)
                # נשתמש ב-RecursiveCharacterTextSplitter רק למשפטים ארוכים מאוד
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                emergency_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self._chunk_size,
                    chunk_overlap=0,
                    separators=[" ", ""]
                )
                sub_chunks = emergency_splitter.split_text(sentence)
                chunks.extend(sub_chunks)
                continue
            
            # חישוב האורך עם רווח בין משפטים
            space_needed = 1 if current_chunk else 0
            new_total_length = current_length + space_needed + sentence_length
            
            # בדיקה אם הוספת המשפט הנוכחי יעבור את הגבול
            if new_total_length > self._chunk_size and current_chunk:
                # שמירת ה-chunk הנוכחי
                chunks.append(' '.join(current_chunk))
                
                # יצירת overlap אם צריך
                if self._chunk_overlap > 0:
                    # לוקח משפטים אחרונים מה-chunk הקודם ל-overlap
                    overlap_sentences = self._get_overlap_sentences(
                        current_chunk, 
                        self._chunk_overlap
                    )
                    current_chunk = overlap_sentences + [sentence]
                    # חישוב אורך מדויק
                    current_length = len(' '.join(current_chunk))
                else:
                    current_chunk = [sentence]
                    current_length = sentence_length
            else:
                current_chunk.append(sentence)
                # עדכון אורך: כל המשפטים + רווחים ביניהם
                current_length = len(' '.join(current_chunk))
        
        # הוספת ה-chunk האחרון אם יש
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """מחלק טקסט למשפטים תוך שמירה על גבולות משפטים"""
        # ניקוי טקסט בסיסי
        text = text.strip()
        if not text:
            return []
        
        # חלוקה לפי סימני סוף משפט
        # מחפש: נקודה/סימן שאלה/קריאה, אפשרי מרכאות/סוגריים, ואז רווח(ים)
        matches = list(self.sentence_end_pattern.finditer(text))
        
        if not matches:
            # אין סימני פיסוק, מחזירים את כל הטקסט כמשפט אחד
            return [text]
        
        # בניית משפטים מהחלקים והתאמות
        sentences = []
        last_end = 0
        for i, match in enumerate(matches):
            # הטקסט לפני הסימן
            sentence_start = last_end
            sentence_end = match.end()
            sentence = text[sentence_start:sentence_end].strip()
            
            if sentence:
                sentences.append(sentence)
            
            last_end = sentence_end
        
        # הוספת הטקסט האחרון (אחרי סימן הפיסוק האחרון)
        if last_end < len(text):
            remaining = text[last_end:].strip()
            if remaining:
                sentences.append(remaining)
        
        # ניקוי משפטים ריקים
        sentences = [s for s in sentences if s.strip()]
        
        # אם לא נמצאו משפטים, מחזירים את כל הטקסט
        if not sentences:
            return [text]
        
        return sentences
    
    def _get_overlap_sentences(self, sentences: List[str], overlap_size: int) -> List[str]:
        """מחזיר משפטים אחרונים עבור overlap"""
        overlap_sentences = []
        overlap_length = 0
        
        # מתחיל מהסוף ומוסיף משפטים עד שמגיעים ל-overlap_size
        for sentence in reversed(sentences):
            sentence_length = len(sentence) + 1  # +1 עבור הרווח
            if overlap_length + sentence_length > overlap_size:
                break
            overlap_sentences.insert(0, sentence)
            overlap_length += sentence_length
        
        return overlap_sentences
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """מחלק רשימת מסמכים"""
        chunks = []
        for doc in documents:
            texts = self.split_text(doc.page_content)
            for text in texts:
                chunk = Document(
                    page_content=text,
                    metadata=doc.metadata.copy()
                )
                chunks.append(chunk)
        return chunks


class DocumentLoader:
    """מחלקה לטעינת ועיבוד מסמכים"""
    
    def __init__(self, chunking_method: Optional[str] = None, embeddings_model=None):
        """
        Args:
            chunking_method: סוג חלוקה - "semantic", "sentence_aware", "recursive"
                           אם None, משתמש ב-CHUNKING_METHOD מ-config
            embeddings_model: מודל embeddings לשימוש ב-SemanticChunker (חובה אם chunking_method="semantic")
        """
        if chunking_method is None:
            chunking_method = CHUNKING_METHOD
        
        self.chunking_method = chunking_method
        
        if chunking_method == "semantic":
            if embeddings_model is None:
                raise ValueError("עבור semantic chunking נדרש embeddings_model")
            try:
                from langchain_experimental.text_splitter import SemanticChunker
                # SemanticChunker לא מקבל chunk_size, אז נשתמש בו לחלוקה סמנטית
                # ואז נגביל גודל עם RecursiveCharacterTextSplitter
                self.semantic_splitter = SemanticChunker(
                    embeddings=embeddings_model,
                    breakpoint_threshold_type="percentile",
                    breakpoint_threshold_amount=SEMANTIC_CHUNK_THRESHOLD * 100,
                )
                # splitter שני להגבלת גודל
                self.size_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP,
                    length_function=len,
                    separators=["\n\n", "\n", ". ", " ", ""]
                )
                # נשתמש ב-wrapper מותאם אישית
                self.text_splitter = None
                print(f"✅ משתמש ב-SemanticChunker (threshold: {SEMANTIC_CHUNK_THRESHOLD}) עם הגבלת גודל")
            except ImportError as e:
                print(f"⚠️ SemanticChunker לא זמין ({e}), נופל ל-sentence_aware")
                self.text_splitter = SentenceAwareTextSplitter(
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP
                )
                self.chunking_method = "sentence_aware"
            except TypeError as e:
                # אם יש בעיה עם הפרמטרים של SemanticChunker
                print(f"⚠️ שגיאה ב-SemanticChunker ({e}), נופל ל-sentence_aware")
                self.text_splitter = SentenceAwareTextSplitter(
                    chunk_size=CHUNK_SIZE,
                    chunk_overlap=CHUNK_OVERLAP
                )
                self.chunking_method = "sentence_aware"
        elif chunking_method == "sentence_aware":
            self.text_splitter = SentenceAwareTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP
            )
        else:  # recursive
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
    
    def _split_documents_semantic(self, documents: List[Document]) -> List[Document]:
        """חלוקה דו-שלבית: קודם סמנטית, אחר כך הגבלת גודל"""
        # שלב 1: חלוקה סמנטית
        semantic_chunks = self.semantic_splitter.split_documents(documents)
        
        # שלב 2: הגבלת גודל - רק אם יש chunks גדולים מדי
        final_chunks = []
        for chunk in semantic_chunks:
            if len(chunk.page_content) > CHUNK_SIZE:
                # אם ה-chunk גדול מדי, נחלק אותו שוב
                sub_chunks = self.size_splitter.split_documents([chunk])
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)
        
        return final_chunks
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """
        טוען PDF ומחזיר רשימת chunks
        
        Args:
            file_path: נתיב לקובץ PDF
            
        Returns:
            רשימת Document objects עם metadata
        """
        print(f"📄 טוען PDF: {file_path}")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"הקובץ לא נמצא: {file_path}")
        
        documents = []
        use_pdfplumber = PDFPLUMBER_AVAILABLE
        
        if use_pdfplumber:
            # שימוש ב-pdfplumber - טוב יותר מהמימוש הקודם
            try:
                with pdfplumber.open(file_path) as pdf:
                    total_pages = len(pdf.pages)
                    print(f"   נמצאו {total_pages} עמודים")
                    
                    for page_num, page in enumerate(pdf.pages, start=1):
                        try:
                            text = page.extract_text()
                            if text and text.strip():
                                # יצירת Document עם metadata
                                doc = Document(
                                    page_content=text,
                                    metadata={
                                        "source": os.path.basename(file_path),
                                        "page": page_num,
                                        "total_pages": total_pages,
                                        "file_path": str(file_path)
                                    }
                                )
                                documents.append(doc)
                        except Exception as e:
                            print(f"   ⚠️ שגיאה בעמוד {page_num}: {e}")
                            continue
            except Exception as e:
                print(f"   ⚠️ שגיאה ב-pdfplumber: {e}, מנסה PyPDF2...")
                use_pdfplumber = False
        
        if not use_pdfplumber or not documents:
            # fallback ל-PyPDF2
            try:
                from PyPDF2 import PdfReader
                reader = PdfReader(file_path)
                total_pages = len(reader.pages)
                if not documents:  # רק אם לא נטענו עדיין
                    print(f"   נמצאו {total_pages} עמודים (PyPDF2)")
                
                for page_num, page in enumerate(reader.pages, start=1):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            doc = Document(
                                page_content=text,
                                metadata={
                                    "source": os.path.basename(file_path),
                                    "page": page_num,
                                    "total_pages": total_pages,
                                    "file_path": str(file_path)
                                }
                            )
                            documents.append(doc)
                    except Exception as e:
                        print(f"   ⚠️ שגיאה בעמוד {page_num}: {e}")
                        continue
            except ImportError:
                if not documents:
                    raise ImportError("נדרש pdfplumber או PyPDF2. התקן: pip install pdfplumber")
        
        if not documents:
            print(f"   ⚠️ לא נמצא תוכן במסמך")
            return []
        
        print(f"   ✅ נטענו {len(documents)} עמודים עם תוכן")
        
        # חלוקה לקטעים קטנים יותר
        chunking_info = f"method: {self.chunking_method}, size: {CHUNK_SIZE}, overlap: {CHUNK_OVERLAP}"
        print(f"   🔪 מחלק לקטעים ({chunking_info})...")
        if self.text_splitter is None:
            # semantic chunking - משתמש בפונקציה מותאמת אישית
            chunks = self._split_documents_semantic(documents)
        else:
            chunks = self.text_splitter.split_documents(documents)
        
        # הוספת chunk_id לכל chunk
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunking_method"] = self.chunking_method
        
        print(f"   ✅ נוצרו {len(chunks)} קטעים")
        
        return chunks
    
    def load_docx(self, file_path: str) -> List[Document]:
        """
        טוען Word document (כולל טבלאות)
        
        Args:
            file_path: נתיב לקובץ DOCX
            
        Returns:
            רשימת Document objects
        """
        print(f"📄 טוען Word: {file_path}")
        
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError("נדרש python-docx. התקן: pip install python-docx")
        
        doc = DocxDocument(file_path)
        full_text = []
        
        # חילוץ טקסט מפסקאות
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)
        
        # חילוץ טקסט מטבלאות בפורמט Markdown
        for table_idx, table in enumerate(doc.tables):
            if len(table.rows) == 0:
                continue
                
            # המרה לטבלת Markdown
            markdown_rows = []
            
            # קביעת מספר העמודות מהשורה הראשונה
            first_row = []
            for cell in table.rows[0].cells:
                cell_text = cell.text.strip().replace('\n', ' ').replace('|', '\\|')
                first_row.append(cell_text if cell_text else "")
            
            num_columns = len(first_row) if first_row else 0
            if num_columns == 0:
                continue  # דילוג על טבלאות ריקות
            
            # הוספת שורה ראשונה (כותרת או נתונים)
            has_header = any(first_row) and len(table.rows) > 1
            if has_header:
                markdown_rows.append("| " + " | ".join(first_row) + " |")
                # שורת הפרדה
                markdown_rows.append("| " + " | ".join(["---"] * num_columns) + " |")
                start_row = 1
            else:
                # אם אין כותרת, השורה הראשונה היא נתונים
                if any(first_row):
                    markdown_rows.append("| " + " | ".join(first_row) + " |")
                start_row = 1
            
            # שאר השורות
            for row in table.rows[start_row:]:
                row_cells = []
                for cell in row.cells:
                    cell_text = cell.text.strip().replace('\n', ' ').replace('|', '\\|')
                    row_cells.append(cell_text if cell_text else "")
                
                # התאמה למספר העמודות
                if len(row_cells) < num_columns:
                    row_cells.extend([""] * (num_columns - len(row_cells)))
                elif len(row_cells) > num_columns:
                    row_cells = row_cells[:num_columns]
                
                if any(row_cells):  # רק אם יש תוכן בשורה
                    markdown_rows.append("| " + " | ".join(row_cells) + " |")
            
            if markdown_rows:
                # הוספת כותרת לטבלה
                full_text.append(f"\n### טבלה {table_idx + 1}")
                full_text.extend(markdown_rows)
                full_text.append("")  # שורה ריקה אחרי הטבלה
        
        text = "\n".join(full_text)
        
        if not text.strip():
            print("   ⚠️ המסמך ריק")
            return []
        
        print(f"   ✅ נמצאו {len(doc.paragraphs)} פסקאות ו-{len(doc.tables)} טבלאות")
        
        doc = Document(
            page_content=text,
            metadata={
                "source": os.path.basename(file_path),
                "file_path": str(file_path),
                "num_paragraphs": len(doc.paragraphs),
                "num_tables": len(doc.tables)
            }
        )
        
        if self.text_splitter is None:
            # semantic chunking - משתמש בפונקציה מותאמת אישית
            chunks = self._split_documents_semantic([doc])
        else:
            chunks = self.text_splitter.split_documents([doc])
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_index"] = i
        
        print(f"   ✅ נוצרו {len(chunks)} קטעים")
        
        return chunks
    
    def load_txt(self, file_path: str) -> List[Document]:
        """
        טוען קובץ טקסט
        
        Args:
            file_path: נתיב לקובץ TXT
            
        Returns:
            רשימת Document objects
        """
        print(f"📄 טוען טקסט: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        if not text.strip():
            print("   ⚠️ הקובץ ריק")
            return []
        
        doc = Document(
            page_content=text,
            metadata={
                "source": os.path.basename(file_path),
                "file_path": str(file_path)
            }
        )
        
        if self.text_splitter is None:
            # semantic chunking - משתמש בפונקציה מותאמת אישית
            chunks = self._split_documents_semantic([doc])
        else:
            chunks = self.text_splitter.split_documents([doc])
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_index"] = i
        
        print(f"   ✅ נוצרו {len(chunks)} קטעים")
        
        return chunks

