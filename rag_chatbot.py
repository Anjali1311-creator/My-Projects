import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from transformers import AutoModelForSeq2SeqLM
"""
This script implements a Retrieval-Augmented Generation (RAG) chatbot using local PDF documents and a local language model.
It uses LangChain for document handling and FAISS for vector storage."""
# Get the current script's directory
pdf_folder_path = os.path.dirname(os.path.abspath(__file__))


def load_all_pdfs(pdf_folder):
    all_docs = []
    for file in os.listdir(pdf_folder):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(pdf_folder, file))
            documents = loader.load()
            all_docs.extend(documents)
    return all_docs

print("Loading PDFs...")
docs = load_all_pdfs(pdf_folder_path)
print(f"Loaded {len(docs)} documents")

# 2. Chunk the documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = splitter.split_documents(docs)
print(f"Total chunks: {len(chunks)}")

# 3. Create vector store with local embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = FAISS.from_documents(chunks, embedding=embeddings)

# Save FAISS index
vector_store.save_local("faiss_index")

# 4. Load a local LLM (like Falcon, Mistral, or Flan-T5)
model_id = "google/flan-t5-base"
#model_id = "tiiuae/falcon-7b-instruct"  # or try: google/flan-t5-large, mistralai/Mistral-7B-Instruct-v0.1
print("Loading local model...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
#model = AutoModelForCausalLM.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)


#pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256)
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer)

llm = HuggingFacePipeline(pipeline=pipe)

# 5. Setup Retrieval-Augmented QA
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True
)

# 6. Ask questions
def ask_question(question):
    print(f"\n====================")
    print(f"Question: {question}")
    result = rag_chain(question)
    print(f"\nAnswer:\n{result['result']}")
    print("\nSources:")
    for i, doc in enumerate(result['source_documents']):
        print(f"\nSource {i+1}:\n{doc.page_content[:500]}...\n")

# 7. Run sample questions
sample_questions = [
    "What are the main components of a RAG model, and how do they interact?",
    "What are the two sub-layers in each encoder layer of the Transformer model?",
    "Explain how positional encoding is implemented in Transformers and why it is necessary.",
    "Describe the concept of multi-head attention in the Transformer architecture. Why is it beneficial?",
    "What is few-shot learning, and how does GPT-3 implement it during inference?"
]

if __name__ == "__main__":
    for q in sample_questions:
        ask_question(q)
