import asyncio
import functools
import inspect
import httpx


def auto_async_run(func):
    """
    Decorator that automatically wraps a function in asyncio.run if it's async
    and called from a non-async context.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if inspect.iscoroutinefunction(func):
            try:
                loop = asyncio.get_running_loop()
                # We're already in an async context
                return func(*args, **kwargs)
            except RuntimeError:
                # We're not in an async context, use asyncio.run
                return asyncio.run(func(*args, **kwargs))
        return func(*args, **kwargs)

    return wrapper


async def get_pokemon_data(name: str):
    url = f"https://pokeapi.co/api/v2/pokemon/{name.lower()}"
    async with httpx.AsyncClient() as client:
        response = await client.get(url)
        if response.status_code == 200:
            data = response.json()
            print(f"Name: {data['name']}")
            print(f"ID: {data['id']}")
            print(f"Types: {[t['type']['name'] for t in data['types']]}")
            return data
        else:
            print(f"Failed to fetch data. Status code: {response.status_code}")
