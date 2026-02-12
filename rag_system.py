import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import JinaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_classic.chains import RetrievalQA

def build_rag_system():
    # 1. Document Loading
    # Using DirectoryLoader covers the bonus requirement for Multiple Documents automatically
    print("Loading documents...")
    loader = DirectoryLoader('./data', glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load() # Load a PDF file from the data/ directory [cite: 8]
    
    # 2. Text Splitting
    print("Splitting texts...")
    # Configure chunk_size and chunk_overlap (suggested: 1000 and 200) [cite: 18]
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200 
    )
    texts = text_splitter.split_documents(documents) # Split document into smaller chunks [cite: 9]
    
    # 3. Embedding & Storage
    print("Creating vector store...")
    # Use Jina AI embeddings [cite: 21]
    jina_api_key = os.getenv("JINA_API_KEY")
    embeddings = JinaEmbeddings(jina_api_key=jina_api_key, model_name="jina-embeddings-v2-base-en")
    
    # Use ChromaDB as the vector database [cite: 20]
    vectorstore = Chroma.from_documents(documents=texts, embedding=embeddings, persist_directory="./chroma_db")
    
    # 4. RAG Chain Setup
    print("Setting up QA Chain...")
    # Use OpenAI GPT model [cite: 25]
    llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    
    # Create a retriever from the vector store [cite: 23]
    # Use RetrievalQA chain to connect retriever with LLM [cite: 24]
    # Setting return_source_documents=True handles the Source Citations bonus 
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True 
    )
    
    return qa_chain

def run_tests_and_save(qa_chain):
    # Run your RAG system with these 3 queries and save results to output/results.txt [cite: 31]
    queries = [
        "What is Crosswalk guards?",
        "What to do if moving through an intersection with a green signal?",
        "What to do when approached by an emergency vehicle?"
    ]
    
    os.makedirs("output", exist_ok=True)
    
    with open("output/results.txt", "w") as f:
        for q in queries:
            print(f"\nProcessing query: {q}")
            response = qa_chain.invoke({"query": q})
            
            # Extract Answer and Sources
            answer = response.get('result', 'Information not found.') # Handle cases where information is not found in the document 
            sources = response.get('source_documents', [])
            
            # Format output
            f.write(f"Q: {q}\n")
            f.write(f"A: {answer}\n")
            
            # Bonus: Source Citations 
            if sources:
                f.write("Sources:\n")
                for doc in sources:
                    f.write(f" - Page {doc.metadata.get('page', 'Unknown')} of {doc.metadata.get('source', 'Unknown')}\n")
            f.write("-" * 40 + "\n")
            
    print("\nTest queries completed. Check output/results.txt.")

def interactive_loop(qa_chain):
    print("\n--- RAG System Ready ---")
    print("Type 'exit' to quit.")
    while True:
        # Accept user questions via command line input [cite: 27]
        user_query = input("\nEnter your question: ")
        if user_query.lower() == 'exit':
            break
            
        response = qa_chain.invoke({"query": user_query})
        # Print answers based on the document content [cite: 28]
        print("\nAnswer:", response.get('result', 'Information not found.'))
        
        sources = response.get('source_documents', [])
        if sources:
            print("Sources:")
            for doc in sources:
                print(f" - Page {doc.metadata.get('page', 'Unknown')} of {doc.metadata.get('source', 'Unknown')}")

if __name__ == "__main__":
    qa_pipeline = build_rag_system()
    
    # First, run the required test queries to generate the output file
    run_tests_and_save(qa_pipeline)
    
    # Then drop into the interactive command line prompt
    interactive_loop(qa_pipeline)