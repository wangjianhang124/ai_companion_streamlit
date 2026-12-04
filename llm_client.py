"""模型接入层：把“云端 DeepSeek / 本地 Ollama”收敛成同一个调用入口。

两个后端都提供 OpenAI 兼容接口，所以差异只在 base_url 和 model 上，
上层界面完全不需要知道自己接的是哪个。
"""

import os
import time

from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"  # 官方型号只有 deepseek-chat / deepseek-reasoner
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

BACKENDS = {
    "cloud": "DeepSeek API（云端）",
    "local": "Ollama（本地）",
}


class BackendError(Exception):
    """后端配置不完整时抛出，界面直接提示，不去发注定失败的请求。"""


def build_client(backend: str, ollama_base_url: str = "", ollama_model: str = ""):
    """返回 (client, model_name)。配置缺失抛 BackendError。"""
    if backend == "cloud":
        api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
        if not api_key:
            raise BackendError("未检测到 DEEPSEEK_API_KEY，请先在 .env 或环境变量中配置")
        return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL), DEEPSEEK_MODEL

    model = (ollama_model or "").strip()
    if not model:
        raise BackendError("请填写本地模型名（与 ollama list 中的名称一致）")
    base_url = (ollama_base_url or DEFAULT_OLLAMA_BASE_URL).strip()
    return OpenAI(api_key="ollama", base_url=base_url), model


def stream_chat(
    client,
    model: str,
    messages: list,
    on_delta=None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    use_stream: bool = True,
    retries: int = 2,
    on_retry=None,
):
    """发起一次对话，边收边回调；返回本轮指标。

    on_delta(str)       每收到一段增量调用一次
    on_retry(int, err)  第 n 次重试前调用一次
    返回 {"text", "ttft_ms", "total_ms", "chars", "attempts"}

    重试策略：只在“还没吐出任何内容”时重试，避免页面上出现重复的半句话。
    """
    last_error = None

    for attempt in range(retries + 1):
        produced = False          # 本轮是否已经向界面吐过内容
        chunks = []
        first_at = None
        start = time.perf_counter()

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=use_stream,
            )

            if use_stream:
                for chunk in resp:
                    if not chunk.choices:
                        continue
                    content = getattr(chunk.choices[0].delta, "content", None)
                    if not content:
                        continue
                    if first_at is None:
                        first_at = time.perf_counter()
                    produced = True
                    chunks.append(content)
                    if on_delta:
                        on_delta(content)
            else:
                content = resp.choices[0].message.content or ""
                first_at = time.perf_counter()
                produced = True
                chunks.append(content)
                if on_delta:
                    on_delta(content)

            end = time.perf_counter()
            text = "".join(chunks)
            return {
                "text": text,
                "ttft_ms": int(((first_at or end) - start) * 1000),
                "total_ms": int((end - start) * 1000),
                "chars": len(text),
                "attempts": attempt + 1,
            }

        except Exception as e:  # 网络中断、限流、鉴权失败都走这里
            last_error = e
            if produced or attempt >= retries:
                raise
            if on_retry:
                on_retry(attempt + 1, e)
            time.sleep(0.8 * (2 ** attempt))  # 0.8s、1.6s 退避

    raise last_error


def estimate_tokens(text: str) -> int:
    """粗估 token 数：中文约 1 token / 1.5 字，英文约 4 字符 / token。

    只用于展示和上下文截断判断，不追求精确，不做额外依赖。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    others = len(text) - cjk
    return int(cjk / 1.5 + others / 4) + 1