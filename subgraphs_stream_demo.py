"""subgraphs_stream_demo.py -- subgraphs=True 是干嘛的，最小可跑版。

一句话：不加它，你只看得到主 agent；加了它，子 agent 说话时也带上“出处”，
前端才分得清是谁在说话。

只跑一道混合问：“订单 20261116001 退了怎么办？”
主 agent 会同时叫查订单的子 agent 和查政策的子 agent。
看日志里的方括号就够了：
  [主 agent]      namespace 是 ()，空的
  [子 agent ...]  namespace 非空，像 ("tools:<id>",)，id 每次跑都不一样，不用背，
                  只要看“空还是不空”就能分清主还是子。

不加 subgraphs=True 对照：同一段代码把 subgraphs=True 改成 False 再跑一遍，
你会发现子 agent 那些 updates 全没了，只剩主 agent 的。
"""

import os
import time

import httpx
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from loguru import logger

load_dotenv()

http_client = httpx.Client(proxy="http://127.0.0.1:7890", timeout=60.0)
llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL_NAME"), http_client=http_client,
)


def fake_check_order(order_id):
    if order_id == "20261116001":
        return "订单 20261116001：已发货，快递运输中，预计明天送达。"
    return "查询不到订单，请确认订单号。"


@tool
def check_order_status(order_id: str) -> str:
    """查一个订单的物流状态，参数是订单号。"""
    time.sleep(1)
    return fake_check_order(order_id)


@tool
def search_shop_docs(question: str) -> str:
    """在店铺资料里搜退货、换货、运费、保修等政策，参数是用户的问题。"""
    time.sleep(1)
    return "退货政策：下单后 7 天内无理由退货，商品需保持完好，退货运费由买家承担。"


# 关键：给每个 agent 起个 name，流里才能认出它。
# name 只是标签，真正分主还是子，靠下面 stream 出来的 namespace 空还是不空。
order_agent = create_agent(
    model=llm, name="order_agent", tools=[check_order_status],
    system_prompt="你是订单查询专员，只回答订单状态，不要回答政策问题。",
)

docs_agent = create_agent(
    model=llm, name="docs_agent", tools=[search_shop_docs],
    system_prompt="你是店铺政策专员，只根据资料回答退货、换货、运费、保修问题，不要查订单。",
)


@tool
def ask_order_agent(order_id: str) -> str:
    """查订单状态时调用这个工具，参数是订单号。"""
    result = order_agent.invoke({
        "messages": [{"role": "user", "content": f"订单 {order_id} 到哪了？"}],
    })
    return result["messages"][-1].text


@tool
def ask_docs_agent(question: str) -> str:
    """查店铺政策（退货/换货/运费/保修）时调用这个工具，参数是用户的问题。"""
    result = docs_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].text


main_agent = create_agent(
    model=llm, name="main_agent", tools=[ask_order_agent, ask_docs_agent],
    system_prompt="你是商家客服，收到问题后决定调用哪个专员；只根据专员回来的结果回答，不要编造",
)

# 对照开关：True 跑一遍，False 再跑一遍，看子 agent 的行有没有了。
# 注意：开关不只是“多不多一个 namespace”——它改了 stream 吐出来的形状：
#   True 时每项是 (namespace, chunk)，要两个变量接；
#   False 时每项只有 chunk，一个变量接。只改 True/False 不改循环，就会报
#   ValueError: not enough values to unpack (expected 2, got 1)。
SUBGRAPHS = True

if __name__ == "__main__":
    question = "订单 20261116001 退了怎么办？"
    logger.debug(f"问题：{question}（subgraphs={SUBGRAPHS}）")
    # subgraphs=True 是这行唯一的关键：打开它，子 agent 的 updates 才会流出来，
    # 每个 chunk 前面多一个 namespace，告诉你它是谁的。
    stream = main_agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="updates",
        subgraphs=SUBGRAPHS,
    )
    for item in stream:
        if SUBGRAPHS:
            namespace, chunk = item
            who = "[主 agent]" if not namespace else f"[子 agent {namespace}]"
        else:
            chunk = item
            who = "[主 agent]"
        for node_name, data in chunk.items():
            messages = data.get("messages", []) if isinstance(data, dict) else []
            last = messages[-1] if messages else None
            text = getattr(last, "text", "") if last is not None else ""
            logger.debug(f"{who} 节点={node_name} 最后一条：{text}")
