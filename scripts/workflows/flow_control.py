from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    Workflow,
    step,
    draw_all_possible_flows,
)
from scripts.utils import auto_async_run


class ProcessingEvent(Event):
    intermediate_result: str


class LoopEvent(Event):
    loop_index: int


class MultipleStepWorkflow(Workflow):
    @step
    async def step_one(self, ev: StartEvent | LoopEvent) -> ProcessingEvent | LoopEvent:
        if isinstance(ev, StartEvent):
            return LoopEvent(loop_index=1)
        if isinstance(ev, LoopEvent) and ev.loop_index < 3:
            return LoopEvent(loop_index=ev.loop_index + 1)
        return ProcessingEvent(intermediate_result=f"looped {ev.loop_index} times")

    @step
    async def step_two(self, ev: ProcessingEvent) -> StopEvent:
        final_result = ev.intermediate_result + "\n step two"
        return StopEvent(result=final_result)


@auto_async_run
async def run_workflow():
    w = MultipleStepWorkflow(timeout=10, verbose=False)
    draw_all_possible_flows(w, "flow.html")
    result = await w.run()
    print(result)
    return result


if __name__ == "__main__":
    run_workflow()
