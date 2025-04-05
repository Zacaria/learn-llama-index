### Run with `uv run -m scripts.multi_agent`

from llama_index.core.agent.workflow import (
    AgentWorkflow,
    ReActAgent,
)
from llama_index.llms.ollama import Ollama
from .tools import query_engine_tool
import asyncio

llm = Ollama(model="qwen2.5")


def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


def subtract(a: int, b: int) -> int:
    """Subtract two numbers"""
    return a - b


# FunctionAgent works for LLMs with a function calling API.
# ReActAgent works for any LLM.
calculator_agent = ReActAgent(
    name="calculator",
    description="Persofrms basic arithmetic operations",
    system_prompt="You are a calculator assistant. Use your tools for any math operations.",
    tools=[add, subtract],
    llm=llm,
)

query_agent = ReActAgent(
    name="info_lookup",
    description="Looks up information in the index about XYZ",
    system_prompt="Use your tool to query a RAG system to answer information about XYZ.",
    tools=[query_engine_tool],
    llm=llm,
)

agent = AgentWorkflow(agents=[calculator_agent, query_agent], root_agent="calculator")


async def main():
    response = await agent.run(user_msg="Can you add 553 and 552 ?")
    print(response)


if __name__ == "__main__":
    loop = asyncio.get_event_loop()
    loop.run_until_complete(main())
    loop.close()
