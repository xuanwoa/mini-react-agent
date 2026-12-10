"""handoffs_skills_demo.py——多 Agent 四种模式里缺代码的两块：Handoffs 和 Skills。

Router 和 Subagents 你已经有了：Router = graph_v3_parallel.py（classify 打标签 + fan_out 分流），
Subagents = subagents_demo.py（主 agent 把两个子 agent 当工具调）。
这个文件只补另外两个，同样三道题，跑完对一下日志就知道区别在哪：
  Handoffs：对话转给谁、控制权就归谁，不回来。
  Skills：始终一个 agent，遇到要按流程办的事，就加载一整套“怎么办”，再一步一步办。
注：正式的图版 Handoffs 是在 StateGraph 里用 Command(goto=...) 切节点，这里用循环 + 换 agent
是同一个意思，先跑通这个再看图的版本。
"""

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


# ================= Part 1：Handoffs（转接，控制权不回来） =================
@tool
def transfer_to_docs_agent(reason: str) -> str:
    """这个问题归政策专员管时，调用这个工具把对话转给政策专员。"""
    return f"已转接给政策专员，原因：{reason}"


order_agent = create_agent(
    model=llm,
    tools=[check_order_status, transfer_to_docs_agent],
    system_prompt="你是订单查询专员，只回答订单状态。遇到退货、换货、运费、保修这类政策问题，不要自己编答案，调用 transfer_to_docs_agent 转给政策专员。",
)

docs_agent = create_agent(
    model=llm,
    tools=[search_shop_docs],
    system_prompt="你是店铺政策专员，只根据资料回答退货、换货、运费、保修问题，不要查订单。接手转过来的对话后，直接回答用户。",
)


def run_handoff(question):
    """从 order_agent 开始，谁接手、最后谁回答，都打印出来。"""
    current = order_agent
    current_name = "order_agent"
    messages = [{"role": "user", "content": question}]
    for _ in range(3):  # 最多转接 3 次，防死循环
        result = current.invoke({"messages": messages})
        messages = result["messages"]
        called = [c["name"] for m in messages for c in getattr(m, "tool_calls", []) or []]
        if "transfer_to_docs_agent" in called and current is order_agent:
            logger.debug("转接：order_agent → docs_agent（控制权交出去了，不回来）")
            current = docs_agent
            current_name = "docs_agent"
            continue
        break
    logger.debug(f"最后回答的是：{current_name}")
    return messages[-1].text


# ================= Part 2：Skills（一个 agent，加载一整套“怎么办”） =================
# 旧版的问题：SKILLS 里每条只有一句话，检索一样能拿到，skill 看不出优势。
# 新版：skill 是一套带分支的操作流程——检索只能给“事实”，给不了“先干什么、再干什么、
# 什么情况下转哪条分支”。流程比系统提示词还长，但只在需要时才加载。
SKILLS = {
    "退货处理": (
        "退货处理流程（按顺序执行，不要跳步）：\n"
        "1. 先问订单号，查下单日期，算出下单到现在的天数。\n"
        "2. 7天内：直接办无理由退货，告诉用户运费由买家承担，寄回地址是浙江省杭州市西湖区仓储中心。\n"
        "3. 超过7天：先问“商品有没有质量问题”，不要直接拒绝。\n"
        "   - 有质量问题：走售后流程，15天内免费换货，也可以退货。\n"
        "   - 没质量问题：拒绝，话术是“超过7天不再受理无理由退货”。\n"
        "4. 办完后告诉用户：退款在售后审核后原路返回。"
    ),
    "投诉升级": (
        "投诉处理流程（按顺序执行）：\n"
        "1. 先道歉安抚，不要辩解。\n"
        "2. 问订单号和具体问题，查订单状态。\n"
        "3. 能解决的当场解决，告诉用户具体时间。\n"
        "4. 解决不了的：告诉用户转人工客服，工作时间每天 9:00-21:00。"
    ),
}


@tool
def load_skill(skill_name: str) -> str:
    """需要某个领域的整套处理流程时，调用这个工具加载对应的 skill，返回它的全部内容。"""
    return SKILLS.get(skill_name, "没有这个 skill，可用的 skill 有：退货处理、投诉升级。")


SKILL_AGENT_PROMPT = (
    "你是商家客服。遇到退货、投诉这类要按流程办的事，先调用 load_skill 加载对应的流程，"
    "再按流程一步一步办；订单问题直接调 check_order_status。所有回答都由你自己出，不用转给别人。"
)

skill_agent = create_agent(
    model=llm,
    tools=[check_order_status, load_skill],
    system_prompt=SKILL_AGENT_PROMPT,
)

# 对照组：同一个问题，不加载 skill 的 agent（只有查单和搜资料两个工具）
plain_agent = create_agent(
    model=llm,
    tools=[check_order_status, search_shop_docs],
    system_prompt="你是商家客服，根据资料回答用户问题。",
)


def run_skills(question):
    """加载了哪个 skill、流程有多长，都打印出来。"""
    result = skill_agent.invoke({"messages": [{"role": "user", "content": question}]})
    messages = result["messages"]
    loaded = [c["args"].get("skill_name") for m in messages
              for c in getattr(m, "tool_calls", []) or [] if c["name"] == "load_skill"]
    n_chars = sum(len(SKILLS[s]) for s in loaded if s in SKILLS)
    logger.debug(f"加载了 skill：{loaded}（流程全文 {n_chars} 字，系统提示词只有 {len(SKILL_AGENT_PROMPT)} 字——流程比提示词还长，但只在需要时才加载）")
    return messages[-1].text


def run_plain(question):
    result = plain_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].text


questions = [
    "订单 20261116001 到哪了？",
    "退了怎么办？",
    "订单 20261116001 退了怎么办？",
]

for q in questions:
    logger.debug(f"========== Handoffs · 问题：{q} ==========")
    start = time.perf_counter()
    answer = run_handoff(q)
    logger.debug(f"最终答案：{answer}")
    logger.debug(f"这道题总耗时：{time.perf_counter() - start:.2f} 秒")

for q in questions:
    logger.debug(f"========== Skills · 问题：{q} ==========")
    start = time.perf_counter()
    answer = run_skills(q)
    logger.debug(f"最终答案：{answer}")
    logger.debug(f"这道题总耗时：{time.perf_counter() - start:.2f} 秒")

# 对照：一道“流程说了算”的题——10 天前买的耳机坏了想退。
# 正确答案不在“7 天”这一条上，在分支上：超过 7 天但有质量问题 → 走售后，不能直接拒绝。
tricky = "我10天前买的耳机坏了，想退货"

logger.debug("========== Skills · 有流程：退货处理 ==========")
start = time.perf_counter()
answer = run_skills(tricky)
logger.debug(f"最终答案：{answer}")
logger.debug(f"这道题总耗时：{time.perf_counter() - start:.2f} 秒")

logger.debug("========== 对照组 · 没加载 skill ==========")
start = time.perf_counter()
answer = run_plain(tricky)
logger.debug(f"最终答案：{answer}")
logger.debug(f"这道题总耗时：{time.perf_counter() - start:.2f} 秒")
