from llama_index.core.agent.workflow import AgentWorkflow, ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama
from scripts.utils import get_pokemon_data
from scripts.utils import auto_async_run



llm = Ollama(model="qwen2.5")


async def get_weaknesses_for_types(types: list[str]) -> str:
    """
    Returns the list of type weaknesses for a given list of pokemon types
    """
    return (
        await llm.complete(f"What are the weaknesses of a Pokemon with types {types} ?")
    ).text

def parse_weaknesses_into_list(weaknesses: str) -> list[str]:
    """
    Returns a python list of weaknesses using a string input of weaknesses
    """
    return [w.strip() for w in weaknesses.split(", ")]


async def get_pokemon_types(pokemon_name: str) -> list[str]:
    """
    Returns the pokemon types from the Pokemon API
    """
    result = await get_pokemon_data(pokemon_name)
    pokemon_types = [t["type"]["name"] for t in result["types"]]
    return pokemon_types


async def get_pokemon_moves(pokemon_name: str) -> list[str]:
    """
    Returns the pokemon moves from the Pokemon API
    """
    result = await get_pokemon_data(pokemon_name)
    pokemon_moves = [m["move"]["name"] for m in result["moves"]]
    return pokemon_moves

async def choose_attack_move(types: list[str], moves: list[str]) -> str:
    """
    Returns the best attack move for a given list of types and moves
    """
    return (
        await llm.complete(f"Choose the most effective attack move from {moves} for a Pokemon with types {types}. If moves seem to be equivalent, you return the first one.")
    ).text

choose_attack_agent = ReActAgent(
    name="choose_attack",
    description="Choose the best attack move for the pokemon depending on the opponent's weaknesses.",
    system_prompt="You are a PVP Pokemon expert that can choose the best attack move for a Pokemon given a list of weaknesses types. You respond only with exactly one move name and nothing else.",
    tools=[
        FunctionTool.from_defaults(get_pokemon_types),
        FunctionTool.from_defaults(get_pokemon_moves),
        # FunctionTool.from_defaults(choose_attack_move),
    ],
    llm=llm,
)

choose_attack_types_agent = ReActAgent(
    name="choose_attack_types",
    description="Choose the best attack type to attack a pokemon depending on this pokemon's weaknesses.",
    system_prompt="You are a PVP Pokemon expert that can choose the best attack type against a Pokemon. You respond only with a list of types separated by commas and nothing else.",
    tools=[
        FunctionTool.from_defaults(get_weaknesses_for_types),
        FunctionTool.from_defaults(parse_weaknesses_into_list),
        FunctionTool.from_defaults(get_pokemon_types),
    ],
    llm=llm,
)

def check_response(response: str) -> str:
    """
    Checks whether the response is a valid attack move name
    """
    return llm.complete(f"Is {response} a valid attack move?").text

root_agent = ReActAgent(
    name="response_agent",
    description="You are a strict response checker. You make sure the provided response constitutes exactly one attack move name. If the response is not a valid attack move name, you will ask the agents to start again and determine a valid attack move name.",
    agents=[choose_attack_agent, choose_attack_types_agent],
    verbose=False,
    system_prompt="You are a strict response checker. You make sure the provided response constitutes exactly one attack move name. If the response is not a valid attack move name, you will ask the agents to start again and determine a valid attack move name.",
    tools=[
        FunctionTool.from_defaults(get_pokemon_moves),
        FunctionTool.from_defaults(check_response),
    ],
    llm=llm,
    timeout=100,
)

attacker_pokemon = "Tyranitar"
receiver_pokemon = "Charizard"

workflow = AgentWorkflow(
    agents=[root_agent, choose_attack_types_agent, choose_attack_agent],
    root_agent="response_agent",
    verbose=True,
    timeout=100,
)



@auto_async_run
async def run_workflow():
    w = workflow
    result = await w.run(
        user_msg=f"What would be the most effective attack move for {attacker_pokemon} against {receiver_pokemon}? You respond only with exactly one attack move name and nothing else."
    )
    print(result)
    return result


if __name__ == "__main__":
    run_workflow()
