"""reasoning_stream_demo.py -- 文档里 Claude 那段，改成你的 ChatOpenAI 版。

改动（相对原版）：
  1. ChatAnthropic 换成你的 ChatOpenAI，model 从 env 里取（现在是 gpt-5.6-luna）。
  2. thinking={"type": "enabled", ...} 是 Claude 的参数，OpenAI 没有，删掉；
     换成 Responses API 三件套：use_responses_api=True、
     output_version="responses/v1"、reasoning={"effort": "medium", "summary": "auto"}。
     没有 summary="auto"，模型不返回思考摘要。
  3. 其余原样：create_agent + stream_events(version="v3")，
     先读 message.reasoning（思考），再读 message.text（正文）。

跑完你应该看到：
  - [thinking] 那段有东西：说明中转站把思考摘要透传回来了。
  - [thinking] 那段是空的、只有正文：说明模型内部推理了（用量里会有 reasoning_tokens），
    但思考文字没透传回来，代码本身不会崩，只是 reasoning 循环零次。
  - 如果直接报错说不支持 Responses API：就是中转站不支持这条路，
    把 use_responses_api / output_version / reasoning 三行删掉再跑，
    只剩 message.text，思考那段永远是空的。

注意：思考摘要不是完整思维链，只是模型给出的摘要；而且 GPT 这类模型
常常只在开头和结尾给摘要，工具调用中间不一定给，这是模型行为，不是 bug。
"""

import os

import httpx
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from loguru import logger

load_dotenv()


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


http_client = httpx.Client(proxy="http://127.0.0.1:7890", timeout=60.0)
llm = ChatOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"), api_key=os.getenv("OPENAI_API_KEY"),
    model=os.getenv("OPENAI_MODEL_NAME"), http_client=http_client,
    use_responses_api=True,
    output_version="responses/v1",
    reasoning={"effort": "medium", "summary": "auto"},
)

agent = create_agent(model=llm, tools=[get_weather])

stream = agent.stream_events(
    {"messages": [{"role": "user", "content": "What is the weather in SF?"}]},
    version="v3",
)
for message in stream.messages:
    for token in message.reasoning:
        print(f"[thinking] {token}", end="")
    for token in message.text:
        print(token, end="", flush=True)
    print()
logger.debug("跑完：上面 [thinking] 有内容 = 思考摘要透传回来了；只有正文 = 没透传回来。")
