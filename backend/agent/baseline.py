"""Baseline agent built with LangChain's prebuilt ``create_agent`` (``langchain.agents``).

Same model, tools, prompt and answer schema as the custom graph, but no verify loop:
the answer is shown as the model wrote it. Verification still runs afterward so the
evaluation can measure citation validity for both.
"""

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from .llm import AgentConfig
from .prompts import SYSTEM_PROMPT
from .schemas import AgentAnswer, AgentResult
from .verify import collect_evidence, verify_answer


def build_baseline_agent(model: BaseChatModel, tools: list[BaseTool], checkpointer=None):
    return create_agent(
        model,
        tools,
        system_prompt=SYSTEM_PROMPT,
        response_format=AgentAnswer,
        checkpointer=checkpointer,
    )


async def run_baseline(agent, question: str, thread_id: str, limits: AgentConfig = AgentConfig()) -> AgentResult:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * limits.max_tool_rounds + 6}
    state = await agent.ainvoke({"messages": [HumanMessage(question)]}, config)
    messages = state["messages"]
    answer = state.get("structured_response")
    if isinstance(answer, dict):
        answer = AgentAnswer.model_validate(answer)
    report = verify_answer(answer, collect_evidence(messages))
    usage = [m.usage_metadata or {} for m in messages if isinstance(m, AIMessage)]
    i = sum(int(u.get("input_tokens", 0)) for u in usage)
    o = sum(int(u.get("output_tokens", 0)) for u in usage)
    shown = answer or AgentAnswer(summary="No structured answer was produced.", enough_evidence=False)
    return AgentResult(
        status="answered" if shown.enough_evidence else "not_enough_evidence",
        answer=shown,
        verification=report,
        first_draft_verification=report,
        # create_agent returns the structured answer as a call to an "AgentAnswer" tool; that is not a research step.
        tool_rounds=sum(
            1 for m in messages
            if isinstance(m, AIMessage) and any(c["name"] != AgentAnswer.__name__ for c in m.tool_calls)
        ),
        input_tokens=i,
        output_tokens=o,
        estimated_cost_usd=limits.cost(i, o),
    )
