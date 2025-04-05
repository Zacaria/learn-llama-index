# from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI

from llama_index.llms.ollama import Ollama

llm = Ollama(model="takenusername/gpt-4o-precise")

print(llm.complete("Hello, how are you ?"))
