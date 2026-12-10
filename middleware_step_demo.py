"""middleware_step_demo.py -- 你贴的那段代码的最小可跑版，只改了三处让它能跑。

一句话：同一个 agent，分两步走。
  第 1 步 triage（分诊）：模型只能看到 record_warranty_status，先把保修状态记下来。
  第 2 步 specialist（售后专员）：保修状态记好后，模型只能看到 provide_solution / escalate，给方案。

跑完你应该看到：
  第 1 轮后：current_step=specialist，warranty_status=in_warranty
  第 2 轮答案：免费换货那套（不再问保修状态）

原代码缺的三样，这里都补上了：model（你的 ChatOpenAI）、provide_solution、escalate。
原代码的 .format(**request.state) 改成了 f-string：state 里键太多，format 容易踩坑，
只取 warranty_status 一个值就够了。
"""

import os
from collections.abc import Callable

import httpx
from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, wrap_model_call
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from loguru import logger

load_dotenv()

http_client = httpx.Client(proxy="http://127.0.0.1:7890", timeout=60.0)
llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL_NAME"), http_client=http_client,
)


# 1. 状态：比普通 AgentState 多两个字段，就是一张“现在走到哪了”的小纸条。
class SupportState(AgentState):
    current_step: str = "triage"  # 一开始永远是 triage
    warranty_status: str | None = None  # 还没问到，就是 None


# 2. 三个工具。注意：只有 record_warranty_status 返回 Command，它是唯一能“翻页”的工具。
@tool
def provide_solution(issue: str, runtime: ToolRuntime[None, SupportState]) -> str:
    """给出售后方案，参数是用户的问题。保修状态从 state 里读，不让模型自己编。"""
    status = runtime.state.get("warranty_status")
    if status == "in_warranty":
        return f"在保修期内：{issue} 可以免费换货，运费由商家承担，寄回地址是浙江省杭州市西湖区仓储中心。"
    return f"已过保：{issue} 走付费维修，维修费按检测结果报价，修不好可以转人工再谈。"


@tool
def escalate(reason: str) -> str:
    """解决不了时转人工客服，参数是转人工的原因。"""
    return f"已转人工客服，原因：{reason}，工作时间每天 9:00-21:00。"


@tool
def record_warranty_status(
    status: str, runtime: ToolRuntime[None, SupportState]
) -> Command:
    """记录保修状态并翻到下一步。status 只能填 in_warranty（在保）或 out_of_warranty（过保）。"""
    return Command(update={
        "messages": [
            ToolMessage(
                content=f"Warranty status recorded: {status}",
                tool_call_id=runtime.tool_call_id,
            )
        ],
        "warranty_status": status,
        # 关键一行：把 current_step 从 triage 改成 specialist，下一次模型调用就换人了。
        "current_step": "specialist",
    })


# 3. 中间件：每次调模型之前都先跑一遍，像门口的换班表。
@wrap_model_call
def apply_step_config(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    step = request.state.get("current_step", "triage")
    warranty = request.state.get("warranty_status", "未知")
    if step == "triage":
        prompt = "你是分诊员。只做一件事：问清耳机保修状态，拿到 in_warranty 或 out_of_warranty 后，调用 record_warranty_status 记录，不要自己给解决方案。"
        tools = [record_warranty_status]
    else:
        prompt = (
            f"你是售后专员。保修状态是 {warranty}：在保（in_warranty）就给免费换货方案，"
            "过保就给付费维修方案，解决不了调用 escalate 转人工，不要再问保修状态。"
        )
        tools = [provide_solution, escalate]
    logger.debug(f"中间件：current_step={step}，这次模型能用的工具={[t.name for t in tools]}")
    return handler(request.override(system_prompt=prompt, tools=tools))


# 4. 建 agent：tools 里要把三个工具全列上，中间件每次只放出其中一部分。
#    checkpointer 只是“记住了”，要同一个 thread_id 两轮才连得上，见下面的 config。
agent = create_agent(
    model=llm,
    tools=[record_warranty_status, provide_solution, escalate],
    state_schema=SupportState,
    middleware=[apply_step_config],
    checkpointer=InMemorySaver(),
)

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "warranty-demo-1"}}

    result1 = agent.invoke(
        {"messages": [{"role": "user", "content": "我的耳机坏了，还在保修期内"}]},
        config=config,
    )
    logger.debug(f"第 1 轮后：current_step={result1.get('current_step')}，warranty_status={result1.get('warranty_status')}")
    logger.debug(f"第 1 轮答案：{result1['messages'][-1].text}")

    result2 = agent.invoke(
        {"messages": [{"role": "user", "content": "那怎么办？"}]},
        config=config,
    )
    logger.debug(f"第 2 轮后：current_step={result2.get('current_step')}，warranty_status={result2.get('warranty_status')}")
    logger.debug(f"第 2 轮答案：{result2['messages'][-1].text}")
