"""Q13 样例：fan-out 和 Send 的区别，一文件对照版。

不用模型、不用联网，纯假数据，跑起来只看两点：
  fan-out：不同节点，并行跑不同的活 —— check_order 查单，search_docs 查政策。
  Send：同一个节点，并行跑多份不同的数据 —— check_one 查三张单，跑三份。

口头版（照着说就行）：
  “fan-out 是条件边返回节点名的列表，不同节点并行跑不同的活，分支是图里写死的；
   Send 是返回 Send 对象，同一个节点带不同参数并行跑多份，跑几份由运行时的数据决定。”

易错：别说 Send 就是“更多 fan-out 分支”。一个是节点不同，一个是数据不同。
"""

import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


def fake_check_order(order_id):
    return f"订单 {order_id}：已发货，快递运输中。"


def fake_search_docs(question):
    return "退货政策：下单后 7 天内无理由退货。"


# ---------- fan-out：节点不同 ----------
class FanoutState(TypedDict):
    question: str
    order_result: str
    policy_result: str


def fan_out(state: FanoutState):
    # 返回节点名的列表：图里写死有哪两个分支，条件只决定走哪个/走几个。
    targets = []
    if "订单" in state["question"]:
        targets.append("check_order")
    if "退" in state["question"]:
        targets.append("search_docs")
    return targets


def check_order_node(state: FanoutState):
    print("  [fan-out] check_order 在跑")
    return {"order_result": fake_check_order("20261116001")}


def search_docs_node(state: FanoutState):
    print("  [fan-out] search_docs 在跑")
    return {"policy_result": fake_search_docs(state["question"])}


def answer_node(state: FanoutState):
    print(f"  [fan-out] 答案：{state['order_result']} {state['policy_result']}")
    return {}


fanout_graph = StateGraph(FanoutState)
fanout_graph.add_node("check_order", check_order_node)
fanout_graph.add_node("search_docs", search_docs_node)
fanout_graph.add_node("answer", answer_node)
fanout_graph.add_conditional_edges(START, fan_out)
fanout_graph.add_edge("check_order", "answer")
fanout_graph.add_edge("search_docs", "answer")
fanout_graph.add_edge("answer", END)
fanout_app = fanout_graph.compile()


# ---------- Send：数据不同 ----------
class SendState(TypedDict):
    order_ids: list
    order_id: str
    results: Annotated[list, operator.add]


def plan_node(state: SendState):
    # 订单有几张，运行时才知道；这里是 3 张。
    return {"order_ids": ["20261116001", "20261116002", "20261116003"]}


def send_out(state: SendState):
    # 返回 Send 对象的列表：同一个节点 check_one，带不同的 order_id 跑多份。
    return [Send("check_one", {"order_id": oid}) for oid in state["order_ids"]]


def check_one_node(state: SendState):
    print(f"  [Send] check_one 在跑，order_id={state['order_id']}")
    return {"results": [fake_check_order(state["order_id"])]}


def reduce_node(state: SendState):
    print(f"  [Send] 汇总：{state['results']}")
    return {}


send_graph = StateGraph(SendState)
send_graph.add_node("plan", plan_node)
send_graph.add_node("check_one", check_one_node)
send_graph.add_node("reduce", reduce_node)
send_graph.add_edge(START, "plan")
send_graph.add_conditional_edges("plan", send_out)
send_graph.add_edge("check_one", "reduce")
send_graph.add_edge("reduce", END)
send_app = send_graph.compile()


if __name__ == "__main__":
    print("=== fan-out：两个不同节点并行 ===")
    start = time.perf_counter()
    fanout_app.invoke({
        "question": "订单 20261116001 退了怎么办？",
        "order_result": "", "policy_result": "",
    })
    print(f"  耗时：{time.perf_counter() - start:.2f} 秒\n")

    print("=== Send：同一个节点，并行跑 3 份数据 ===")
    start = time.perf_counter()
    send_app.invoke({"order_ids": [], "order_id": "", "results": []})
    print(f"  耗时：{time.perf_counter() - start:.2f} 秒")
