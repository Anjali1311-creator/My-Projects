import os
import gradio as gr
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# ====== CONFIG ======
PDF_PATH = r"Medical_book.pdf"
INDEX_DIR = "medical_faiss_index"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ====== LOAD OR CREATE INDEX ======
def load_or_create_index():
    if os.path.exists(INDEX_DIR):
        print("[INFO] Loading existing FAISS index...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return FAISS.load_local(INDEX_DIR, embeddings)
    
    print("[INFO] Creating FAISS index from PDF...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    docs = splitter.split_documents(pages)
    
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(INDEX_DIR)
    
    return vectorstore

# ====== SETUP LOCAL LLM ======
def setup_qa_chain():
    print("[INFO] Loading local model...")
    model_name = "google/flan-t5-base"  # lightweight, local
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_length=512)
    local_llm = HuggingFacePipeline(pipeline=pipe)
    
    vectorstore = load_or_create_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    return RetrievalQA.from_chain_type(
        llm=local_llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=False  # Can be enabled if needed
    )

qa_chain = setup_qa_chain()

# ====== CHATBOT FUNCTION ======
def medical_chatbot(query):
    if not query.strip():
        return "Please enter a valid medical question."
    
    result = qa_chain({"query": query})
    return result["result"]

# ====== GRADIO INTERFACE ======
iface = gr.Interface(
    fn=medical_chatbot,
    inputs=gr.Textbox(lines=2, placeholder="Ask a medical question..."),
    outputs="text",
    title="🩺 Local Medical Chatbot (No API Key)",
    description="Chat with the Gale Encyclopedia of Medicine using a fully local RAG pipeline."
)

# ====== RUN APP ======
if __name__ == "__main__":
    iface.launch(share=True)
