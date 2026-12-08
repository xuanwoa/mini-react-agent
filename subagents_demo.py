import os
import time

import httpx
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

load_dotenv()
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

http_client = httpx.Client(proxy="http://127.0.0.1:7890", timeout=60.0)

llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL_NAME"), http_client=http_client,
)

shop_docs = [
    "退货政策：下单后 7 天内无理由退货，商品需保持完好，退货运费由买家承担。",
    "换货政策：商品有质量问题，15 天内免费换货，换货运费由商家承担。",
    "运费：满 99 元包邮，不满 99 元收 8 元运费。",
    "保修：整机保修 1 年，电池保修 6 个月，人为损坏不在保修范围内。",
    "发票：下单时可申请电子发票，发票在发货后 3 个工作日内开具。",
    "客服时间：客服工作时间是每天 9:00-21:00，节假日不休息。",
    "发货时间：每天 16:00 前下单当天发货，16:00 后下单次日发货。",
    "签收：签收时请当面检查商品，如有破损请拒收并联系客服。",
    "优惠券：新用户首单立减 10 元，满 200 元可用 20 元优惠券。",
    "售后地址：退换货请寄回浙江省杭州市西湖区仓储中心，收件人：售后部。",
    "超期退货：超过 7 天不再受理无理由退货，有质量问题走售后流程。",
]

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
chunks = splitter.split_documents([Document(page_content=d) for d in shop_docs])

embeddings = OpenAIEmbeddings(
    model=os.getenv("JINA_MODEL_NAME"),
    base_url=os.getenv("JINA_BASE_URL"),
    api_key=os.getenv("JINA_API_KEY"),
    http_client=http_client,
    check_embedding_ctx_length=False,
)

vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


def fake_check_order(order_id):
    if order_id == "20261116001":
        return "订单 20261116001：已发货，快递运输中，预计明天送达。"
    return "查询不到订单，请确认订单号。"


@tool
def check_order_status(order_id: str) -> str:
    """查一个订单的物流状态，参数是订单号。"""
    time.sleep(1)  # 模拟慢接口：查单要 1 秒
    return fake_check_order(order_id)


@tool
def search_shop_docs(question: str) -> str:
    """在店铺资料里搜退货、换货、运费、保修等政策，参数是用户的问题。"""
    time.sleep(1)
    docs = retriever.invoke(question)
    return "\n".join(d.page_content for d in docs)


# 1：订单子agent——只会查订单状态，不会查政策
order_agent = create_agent(
    model=llm,
    tools=[check_order_status],
    system_prompt="你是订单查询专员，只回答订单状态，不要回答政策问题。",
)

# 2：政策子agent——只会查店铺资料，不会查订单
docs_agent = create_agent(
    model=llm,
    tools=[search_shop_docs],
    system_prompt="你是店铺政策专员，只根据资料回答退货、换货、运费、保修问题，不要查订单。",
)


# 3：把订单子 agent 包成一个工具，让主 agent 能调用它
@tool
def ask_order_agent(order_id: str) -> str:
    """查订单状态时调用这个工具，参数是订单号。"""
    logger.debug("子 agent：check_order 被调用")
    result = order_agent.invoke({
        "messages": [{"role": "user", "content": f"订单 {order_id} 到哪了？"}],
    })
    return result["messages"][-1].text


# 4：把政策子 agent 包成一个工具，同理
@tool
def ask_docs_agent(question: str) -> str:
    """查店铺政策（退货/换货/运费/保修）时调用这个工具，参数是用户的问题。"""
    logger.debug("子 agent：search_docs 被调用")
    result = docs_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].text


# 5：主 agent——手里只有上面两个工具，自己不动手，只决定叫谁
main_agent = create_agent(
    model=llm,
    tools=[ask_order_agent, ask_docs_agent],
    system_prompt="你是商家客服，收到问题后决定调用哪个专员；只根据专员回来的结果回答，不要编造", )

questions = [
    "订单 20261116001 到哪了？",
    "退了怎么办？",
    "订单 20261116001 退了怎么办？",
]

for q in questions:
    logger.debug(f"=============== 问题：{q} ==================")
    start = time.perf_counter()
    result = main_agent.invoke({"messages": [{"role": "user", "content": q}]})
    # 打印这次主 agent 调了哪个（些）工具 = 哪个子 agent 被叫了
    called = []
    for m in result["messages"]:
        for c in getattr(m, "tool_calls", []) or []:
            called.append(c["name"])
    logger.debug(f"这次调用了：{called}")
    logger.debug(f"最终答案：{result['messages'][-1].text}")
    logger.debug(f"这道题总耗时：{time.perf_counter() - start:.2f} 秒")
