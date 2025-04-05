from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.llms.ollama import Ollama
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.embeddings.ollama import OllamaEmbedding

# Configure Ollama LLM
llm = Ollama(model="mistral")
Settings.llm = llm
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")

# Load documents
documents = SimpleDirectoryReader("docs").load_data()

# Create index
index = VectorStoreIndex.from_documents(documents)

# Create query engine
query_engine = index.as_query_engine()

query_engine_tool = QueryEngineTool.from_defaults(
    query_engine=query_engine,
    name="Query Engine",
    description="Query engine for the index",
    return_direct=False,
)
query_engine_agent = AgentWorkflow.from_tools_or_functions(
    [query_engine_tool],
    llm=llm,
    system_prompt="You are a helpful assistant that has access to a database containing persona descriptions.",
)
