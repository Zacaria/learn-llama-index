import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.ingestion import IngestionPipeline
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.readers.smart_pdf_loader import SmartPDFLoader

import asyncio

db = chromadb.PersistentClient(path="./recettes_db")
chroma_collection = db.get_or_create_collection("recettes")
vector_store = ChromaVectorStore(chroma_collection)

print("Chroma vector store initialized")

# llmsherpa_api_url = "https://readers.llmsherpa.com/api/document/developer/parseDocument?renderFormat=all"
# pdf_loader = SmartPDFLoader(llmsherpa_api_url=llmsherpa_api_url)
# pdf_url = "./docs/mini-traite-de-manipulation.pdf"
# documents = pdf_loader.load_data(pdf_url)


async def main():
    documents = SimpleDirectoryReader("./recettes").load_data()

    print("Documents loaded")

    print(documents)

    embed_model = OllamaEmbedding(model_name="bge-m3", embed_model="bge-m3")

    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(), embed_model], vector_store=vector_store
    )
    nodes = await pipeline.arun(documents)

    print("Nodes generated", nodes)

    print("Ingestion pipeline initialized")

    # index = VectorStoreIndex.from_vector_store(vector_store, embed_model)

    index = VectorStoreIndex.from_documents(documents)

    print("Vector store index initialized")

    from llama_index.llms.ollama import Ollama

    llm = Ollama(model="takenusername/gpt-4o-precise")

    print("LLM initialized")

    query_engine = index.as_query_engine(
        llm,
        # refine: create and refine an answer by sequentially going through each retrieved text chunk.
        #   This makes a separate LLM call per Node/retrieved chunk.
        # compact (default): similar to refining but concatenating the chunks beforehand,
        #   resulting in fewer LLM calls.
        # tree_summarize: create a detailed answer by going through each retrieved text chunk
        #   and creating a tree structure of the answer.
        response_mode="tree_summarize",
    )

    print("Query engine initialized")

    # question = "What is the name of the authors of those books ?"
    question = "What is the title of those recipes ?"
    print("Question: ", question)
    answer = query_engine.query(question)
    print("Answer: ", answer)


# nodes = pipeline.run(documents)
# print(nodes)

if __name__ == "__main__":
    asyncio.run(main())
