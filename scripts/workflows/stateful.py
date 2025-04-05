from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
    Context,
)
from scripts.utils import auto_async_run
from scripts.utils import get_pokemon_data

from llama_index.llms.ollama import Ollama

llm = Ollama(model="qwen2.5")


def get_pokemon_weaknesses(types: list[str]) -> str:
    """
    Returns the list of type weaknesses for a given list of types
    """
    return llm.complete(
        f"What are the weaknesses of a Pokemon with types {types} ?"
    ).text


def parse_weaknesses_into_list(weaknesses: str) -> list[str]:
    """
    Returns a python list of weaknesses using a string input of weaknesses
    """
    return [w.strip() for w in weaknesses.split(", ")]


agent = AgentWorkflow.from_tools_or_functions(
    [
        FunctionTool.from_defaults(get_pokemon_weaknesses),
        FunctionTool.from_defaults(parse_weaknesses_into_list),
    ],
    llm=llm,
    system_prompt="You are a helpful assistant that can get the weaknesses of a Pokemon. You respond only with a list of types separated by commas and nothing else.",
)


class ProcessingEvent(Event):
    intermediate_result: str


class ProcessingEvent2(Event):
    pokemon_types: list[str]


class StatefulWorkflow(Workflow):
    @step
    async def setup_query(self, ctx: Context, ev: StartEvent) -> ProcessingEvent:
        await ctx.set("opponent_pokemon", ev.opponent_pokemon)
        return ProcessingEvent(intermediate_result="step one")

    @step
    async def process_query(
        self, ctx: Context, ev: ProcessingEvent
    ) -> ProcessingEvent2:
        opponent_pokemon = await ctx.get("opponent_pokemon")
        result = await get_pokemon_data(opponent_pokemon)

        pokemon_types = [t["type"]["name"] for t in result["types"]]
        print(pokemon_types)
        return ProcessingEvent2(pokemon_types=pokemon_types)

    @step
    async def final_query(self, ctx: Context, ev: ProcessingEvent2) -> StopEvent:
        print("starting agent")
        result = await agent.run(
            f"What are the weaknesses of a Pokemon with types {ev.pokemon_types} ?"
        )
        print("ending agent")
        return StopEvent(result=f"Answer: {result}")


@auto_async_run
async def run_workflow():
    w = StatefulWorkflow(timeout=100, verbose=False)
    result = await w.run(opponent_pokemon="pikachu")
    print(result)
    return result


if __name__ == "__main__":
    run_workflow()
