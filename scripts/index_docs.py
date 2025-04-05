from llama_index.llms.ollama import Ollama
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.ollama import OllamaEmbedding

# Configure Ollama LLM
llm = Ollama(model="mistral")
Settings.llm = llm
Settings.embed_model = OllamaEmbedding(model_name="bge-m3")

# Load documents
documents = SimpleDirectoryReader("docs").load_data()

# Create index
index = VectorStoreIndex.from_documents(documents)

# Create query engine
query_engine = index.as_query_engine()

# Save index
index.save_to_disk("index.json")

print("Index saved to index.json")
