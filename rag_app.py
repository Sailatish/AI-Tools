from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

llm = ChatOllama(model="llama3", temperature=0.7)

# Load PDF
loader = PyPDFLoader("Micro.pdf")
documents = loader.load()

# Split into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=10
)

docs = text_splitter.split_documents(documents)

embeddings = embedding_model.embed_documents(
    [doc.page_content for doc in docs]
)
vector_store = FAISS.from_documents(docs, embedding_model)
user_input = "@Autowired"

results = vector_store.similarity_search(user_input, k=1)
response = llm.invoke([{user_input:results}])
print(response.content)


