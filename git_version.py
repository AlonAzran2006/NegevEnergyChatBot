
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("documents/BMS ETC6000 Manual v2019.pdf")
loaded_docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
document_chunks = splitter.split_documents(loaded_docs)
print(len(document_chunks))

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector_store = FAISS.from_documents(document_chunks, embeddings)
retriever = vector_store.as_retriever(k=3)

query = "כיצד מטפלים בתקלה F13"
relevant_docs = retriever.invoke(query)
context = "\n\n".join(d.page_content for d in relevant_docs)


print("context: ")
print(context)
