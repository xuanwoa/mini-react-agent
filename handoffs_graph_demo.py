"""handoffs_graph_demo.py -- 你贴的那段代码的最小可跑版，只改了两处让它能跑。

一句话：父图里有两个子 agent（销售、客服），谁接不住就把控制权整个交出去，不回来。

跑一遍你应该看到：
  START -> sales_agent（默认先到销售）-> support_agent（销售转接）-> END（客服答完收尾）
  最后答案是客服答的登录问题，不是销售答的。

原代码改动：
  1. model 从 "google_genai:gemini-4-hydrogen" 换成你的 ChatOpenAI，你没有 Gemini 的 key。
  2. 提示词和输入换成中文，跑起来好认。
其余结构原样保留：转接工具、Command(goto=..., graph=Command.PARENT)、
active_agent、两个路由函数、父图的三条条件边。
"""

import os
from typing import Literal

import httpx
from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.messages import AIMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from loguru import logger
from typing_extensions import NotRequired

load_dotenv()

http_client = httpx.Client(proxy="http://127.0.0.1:7890", timeout=60.0)
llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL_NAME"), http_client=http_client,
)


# 1. 状态：比普通 AgentState 多一个 active_agent，就是“现在轮到谁说话”。
class MultiAgentState(AgentState):
    active_agent: NotRequired[str]


def _handoff_messages(runtime: ToolRuntime, note: str) -> list:
    """转接时必须同时带上这两条消息，缺一条历史就断了：

    - 最后一条 AIMessage：里面装着“我要调 transfer 工具”这次工具调用；
    - 一条 ToolMessage：给这次工具调用一个结果，配对才完整。
    只给 ToolMessage 不给 AIMessage，模型会看到一个没人发起的工具结果。
    """
    last_ai_message = next(
        msg for msg in reversed(runtime.state["messages"]) if isinstance(msg, AIMessage)
    )
    return [
        last_ai_message,
        ToolMessage(content=note, tool_call_id=runtime.tool_call_id),
    ]


# 2. 转接工具：返回的不是一句话，而是一道 Command。
#    goto 是“去哪个节点”，graph=Command.PARENT 是关键：
#    不加它，goto 只在子 agent 自己的小图里找节点，找不到；
#    加了它，goto 指的是父图里的节点，控制权才交得出去。
@tool
def transfer_to_sales(runtime: ToolRuntime) -> Command:
    """转给销售专员。"""
    return Command(
        goto="sales_agent",
        update={
            "active_agent": "sales_agent",
            "messages": _handoff_messages(runtime, "Transferred to sales agent from support agent"),
        },
        graph=Command.PARENT,
    )


@tool
def transfer_to_support(runtime: ToolRuntime) -> Command:
    """转给客服专员。"""
    return Command(
        goto="support_agent",
        update={
            "active_agent": "support_agent",
            "messages": _handoff_messages(runtime, "Transferred to support agent from sales agent"),
        },
        graph=Command.PARENT,
    )


# 3. 两个子 agent：每人只有一个转接工具，没有别的工具，也不会互相回头客串。
sales_agent = create_agent(
    model=llm,
    tools=[transfer_to_support],
    system_prompt="你是销售专员，只回答价格、购买问题。遇到登录、技术故障这类问题，不要自己编答案，调用 transfer_to_support 转给客服专员。",
)

support_agent = create_agent(
    model=llm,
    tools=[transfer_to_sales],
    system_prompt="你是客服专员，只回答登录、技术故障问题。遇到价格、购买问题，调用 transfer_to_sales 转给销售专员。",
)


# 4. 父图的两个节点：把整份 state 交给子 agent 去跑。
#    返回值注解写 Command[Literal[...]] 是告诉父图“这个节点可能跳去哪”，
#    好让 LangGraph 画图和校验路由，函数本身返回的是子 agent 跑完的结果。
def call_sales_agent(state: MultiAgentState) -> Command[Literal["sales_agent", "support_agent"]]:
    logger.debug("节点：sales_agent 在跑")
    return sales_agent.invoke(state)


def call_support_agent(state: MultiAgentState) -> Command[Literal["sales_agent", "support_agent"]]:
    logger.debug("节点：support_agent 在跑")
    return support_agent.invoke(state)


# 5. 路由：每跑完一个 agent 就问一次“完了吗，还是接着转？”
def route_after_agent(
    state: MultiAgentState,
) -> Literal["sales_agent", "support_agent", "__end__"]:
    messages = state.get("messages", [])
    if messages:
        last_msg = messages[-1]
        # 最后一条是模型直接给的答案、没带工具调用 = 这轮有人收尾了，结束。
        if isinstance(last_msg, AIMessage) and not last_msg.tool_calls:
            logger.debug("路由：最后一条是直接回答，没有工具调用 -> END")
            return "__end__"
    # 否则就是刚转接完，按 active_agent 指的地方去。
    active = state.get("active_agent", "sales_agent")
    logger.debug(f"路由：active_agent={active}，继续转")
    return active if active else "sales_agent"


def route_initial(
    state: MultiAgentState,
) -> Literal["sales_agent", "support_agent"]:
    # 第一轮 state 里还没有 active_agent，默认先到销售。
    return state.get("active_agent") or "sales_agent"


# 6. 建父图：START 先按 route_initial 分流，跑完每个 agent 再按 route_after_agent 决定去留。
builder = StateGraph(MultiAgentState)
builder.add_node("sales_agent", call_sales_agent)
builder.add_node("support_agent", call_support_agent)
builder.add_conditional_edges(START, route_initial, ["sales_agent", "support_agent"])
builder.add_conditional_edges(
    "sales_agent", route_after_agent, ["sales_agent", "support_agent", END]
)
builder.add_conditional_edges(
    "support_agent", route_after_agent, ["sales_agent", "support_agent", END]
)

graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "你好，我账号登录不上，能帮我吗？"}]}
    )
    logger.debug(f"最后 active_agent={result.get('active_agent')}")
    for msg in result["messages"]:
        logger.debug(f"{type(msg).__name__}：{getattr(msg, 'text', getattr(msg, 'content', ''))}")
    logger.debug(f"最终答案：{result['messages'][-1].text}")
