from langchain_community.document_loaders import TextLoader,PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import os
from langchain_groq import ChatGroq

load_dotenv() # Load environment variables from .env file

# Use your Groq API key with OpenAI-compatible client
# Note: For embeddings, we'll use OpenAI (you can use Groq later)
os.environ["OPENAI_API_KEY"] = os.environ.get("GROQ_API_KEY")
os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

# ===== STEP 1: LOAD DOCUMENT =====
print("\n🔄 Step 1: Loading document...")

# # TODO 1: Load the text file
# loader = TextLoader("travel_info.txt") # Load a local text file about Thailand which serves as our knowledge base for Q&A.
# documents = loader.load() # Load the document into a list of Document objects each containing page_content and metadata.

# Document loader with encoding specified
text_loader = DirectoryLoader(
    "./documents",
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"},
    ) # Load a local PDF file about Thailand which serves as our knowledge base for Q&A.

# Load all .txt and .pdf files from a folder
pdf_loader = DirectoryLoader(
    "./documents",
    glob="**/*.pdf",
    loader_cls=PyPDFLoader,
    show_progress=True
)
text_docs = text_loader.load()
pdf_docs = pdf_loader.load()
documents = text_docs + pdf_docs

print(f"✅ Loaded {len(documents)} document(s)")
print(f"📄 Document preview: {documents[0].page_content[:100]}...")

# ===== STEP 2: SPLIT INTO CHUNKS =====
print("\n🔄 Step 2: Splitting document into chunks...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # TODO: Try different sizes (200, 500, 1000) chunk_size affects how much text is processed at once.
    chunk_overlap=200,     # TODO: Try different overlaps (0, 50, 100) chunk_overlap helps retain context between chunks.
    separators=["\n\n","\n",". ",", "," ",""] # Define separators to split text effectively.
) # Split documents into smaller chunks for better retrieval performance.

chunks = text_splitter.split_documents(documents) # Split the loaded documents into chunks. It returns a list of Document objects, page_content and metadata.

print(f"✅ Split into {len(chunks)} chunks")
print(f"📝 First chunk preview: {chunks[0].page_content[:150]}...")

# ===== STEP 3: CREATE EMBEDDINGS & VECTOR STORE =====
print("\n🔄 Step 3: Creating embeddings and vector store...")

# TODO 3: Create embeddings. Embeddings are numerical representations of text that capture semantic meaning.
# Note: This uses HuggingFace embeddings via langchain-huggingface package.

try:
    # Using Chroma with default embeddings
    from langchain_huggingface import HuggingFaceEmbeddings
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ) # Create embeddings using a HuggingFace model.
    
    # TODO 4: Create vector store from chunks
    # Hint: Chroma.from_documents takes chunks and embeddings
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # Save to disk
    )
    
    print("✅ Vector store created!")

except Exception as e:
    print(f"❌ Error: {e}")
    print("💡 Installing sentence-transformers...")
    os.system("pip install sentence-transformers")
    print("Please run the script again!")
    exit()
    
# ===== STEP 4: CREATE LLM =====
print("\n🔄 Step 4: Setting up LLM...")

# TODO 5: Create LLM instance
# Using Groq through OpenAI-compatible interface
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    groq_api_key=os.environ.get("GROQ_API_KEY")
)

print("✅ LLM ready!")

# ===== STEP 5: CREATE Q&A CHAIN (MODERN WAY) =====
print("\n🔄 Step 5: Creating Q&A chain...")

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Create a prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following:

context: {context}

Question: {input}

Answer:
""")

# Create document chain
document_chain = create_stuff_documents_chain(llm, prompt) # create_stuff_documents_chain is a helper function which creates a chain that stuffs documents into the prompt template and uses the LLM to generate an answer.

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k":20, # Fetch more documents to allow MMR to select the best ones.
        "lambda_mult":0.7, # Balance between relevance and diversity.
        }
) # Retrieve top 3 similar chunks for context and use them to answer the question.

# To tackel user's vague questions, like "tell me about it", we can use Query Rewriting
from langchain_core.prompts import ChatPromptTemplate

query_rewriter = ChatPromptTemplate.from_template("""
You are a query optimization assistant.
Given a user question, rewrite it to be more specific and serchable.
If it references previous context, make it standalone.
If the question is already clear, return it as is.
Also if user did not ask a question, generate a relevant question about Thailand.

Original question: {question}
Chat history: {chat_history}                                                

Rewritten question:""")

# Simple in-memory cache for queries.

# Create retrieval chain
qa_chain = create_retrieval_chain(retriever, document_chain) # Create a retrieval chain that uses the retriever and document chain to answer questions.

# Chat history for query rewriting.
chat_history = []

# Function to get answer with query rewriting.
def get_answer(question, chat_history):
    rewritten = llm.invoke(
        query_rewriter.format(question=question, chat_history=chat_history)
        )
    result = qa_chain.invoke({"input": rewritten.content})
    return result

print("✅ Q&A system ready!")

# ===== STEP 6: INTERACTIVE Q&A =====
print("\n" + "=" * 60)
print("🤖 Ask questions about Thailand!")
print("Type 'exit' to quit, 'help' for examples")
print("=" * 60)

query_cache = {}

while True:
    question = input("\n❓ Your question: ").strip()
    
    if question.lower() in ['exit', 'quit', 'bye']:
        print("👋 Goodbye!")
        break
    
    if not question:
        continue
    
    if question in query_cache:
        print("⚡ Using cached answer...")
        result = query_cache[question]
        print(f"\n💬 Answer: {result}")
    else:
        try:
            docs_with_scores = vectorstore.similarity_search_with_score(question, k=3)
            CONFIDENCE_THRESHOLD = 0.7
        
            if docs_with_scores:
                best_score = docs_with_scores[0][1]
                
                confidence = max(0, (1-best_score)*100)
                print(f"Confidence: {confidence:1f}%")
                
                if best_score < CONFIDENCE_THRESHOLD:
                    print("✅ High confidence in retrieved documents")
                else:
                    print("⚠️  Low confidence - answer may not be accurate")
                
                # Get answer from LLM with query rewriting.
                result = get_answer(question, chat_history)
                # Store in cache for future use.
                query_cache[question] = result['answer']
                
                # Show source chunks
                if result:
                    print(f"\n💬 Answer: {result['answer']}")
                    
                    if 'context' in result:
                        print(f"\n📚 Sources used ({len(result['context'])} chunks):")
                        for i, doc in enumerate(result['context'], 1):
                            source = doc.metadata.get('source','Unknown')
                            preview = doc.page_content.replace('\n', ' ')[:50]
                            print(f"  [{i}] Source:{source} Content: {preview}...")
                
                # Update chat history.
                chat_history.append(f"Q: {question}\nA: {result['answer']}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "-" * 60)