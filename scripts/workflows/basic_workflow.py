## Run with uv run -m scripts.workflows.basic_workflow

from llama_index.core.workflow import StartEvent, StopEvent, Workflow, step
from scripts.utils import auto_async_run


class MyWorkflow(Workflow):
    @step
    async def my_step(self, ev: StartEvent) -> StopEvent:
        return StopEvent(result="Hello World")


@auto_async_run
async def run_workflow():
    w = MyWorkflow(timeout=10, verbose=False)
    result = await w.run()
    print(result)
    return result


if __name__ == "__main__":
    run_workflow()
