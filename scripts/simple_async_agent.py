from llama_index.llms.ollama import Ollama
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.tools import FunctionTool

import asyncio


def multiply(a, b):
    """Multiplies two integers and returns the resulting integer"""
    return a * b


llm = Ollama(model="qwen2.5")
agent = AgentWorkflow.from_tools_or_functions(
    [FunctionTool.from_defaults(multiply)],
    llm=llm,
    # system_prompt="You are a helpful assistant that can multiply two integers."
)

print(agent)

# stateless

# remembering state
from llama_index.core.workflow import Context


async def main():
    response = await agent.run("What is 2 times 2 ?")
    print(response)

    ctx = Context(agent)
    response = await agent.run("My name is Bob.", context=ctx)
    print(response)

    response = await agent.run("What was my name again?", context=ctx)
    print(response)


if __name__ == "__main__":
    loop = asyncio.get_event_loop()
    loop.run_until_complete(main())
