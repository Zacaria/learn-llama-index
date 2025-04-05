from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from scripts.utils import auto_async_run


class ProcessingEvent(Event):
    intermediate_result: str


class MultipleStepWorkflow(Workflow):
    @step
    async def step_one(self, ev: StartEvent) -> ProcessingEvent:
        return ProcessingEvent(intermediate_result="step one")

    @step
    async def step_two(self, ev: ProcessingEvent) -> StopEvent:
        final_result = ev.intermediate_result + " step two"
        return StopEvent(result=final_result)


@auto_async_run
async def run_workflow():
    w = MultipleStepWorkflow(timeout=10, verbose=False)
    result = await w.run()
    print(result)
    return result


if __name__ == "__main__":
    run_workflow()
