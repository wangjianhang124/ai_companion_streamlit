"""AI 智能伴侣 —— 界面层。

只负责：画界面、收输入、把消息交给 llm_client、把会话交给 session_store。
模型调用细节在 llm_client.py，存取细节在 session_store.py。
"""

import os

import streamlit as st

import llm_client as llm
import session_store as store


def load_env():
    """优先用 python-dotenv；没装就退回内置的极简 .env 解析，保证开箱能跑。"""
    try:
        from dotenv import load_dotenv
        load_dotenv()
        return
    except ImportError:
        pass
    if not os.path.exists(".env"):
        return
    with open(".env", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()  # 让同目录下的 .env 生效；没有 .env 时自动回退到系统环境变量

DEFAULT_NICK = "小琪"
DEFAULT_PERSONALITY = "温柔可爱的贵州女孩"

SYSTEM_PROMPT_TEMPLATE = """你叫 {{NICK}}，是用户的对象，好好跟对象唠嗑。
规则：
1. 每次只回1条消息
2. 不写场景、动作描写，只说对话
3. 跟着用户语气走，用户咋说你咋接
4. 回复简短，跟微信聊天一样自然
5. 合适的时候用❤️✨🥰这类emoji
伴侣性格：
    - {{PERSONA}}
严格按上面的规则回复。"""


def build_system_prompt(nick: str, personality: str) -> str:
    """用 replace 注入而不是 % 或 format：用户输入里出现 % 或 {} 都不会炸。"""
    return (
        SYSTEM_PROMPT_TEMPLATE.replace("{{NICK}}", nick or DEFAULT_NICK)
        .replace("{{PERSONA}}", personality or DEFAULT_PERSONALITY)
    )


def init_state():
    ss = st.session_state
    if "messages" not in ss:
        ss.messages = []
    if "nick_name" not in ss:
        ss.nick_name = DEFAULT_NICK
    if "personality" not in ss:
        ss.personality = DEFAULT_PERSONALITY
    if "session_name" not in ss:
        ss.session_name = store.new_session_name()
    if "current_session" not in ss:
        ss.current_session = None  # None 表示还没开始聊，不落盘


def current_session_data() -> dict:
    return {
        "session_name": st.session_state.session_name,
        "messages": st.session_state.messages,
        "nick_name": st.session_state.nick_name,
        "personality": st.session_state.personality,
    }


def reset_to_new_session():
    st.session_state.messages = []
    st.session_state.session_name = store.new_session_name()
    st.session_state.current_session = None
    # 清掉输入控件的缓存值，否则界面还显示上一个会话的昵称和性格
    st.session_state.pop("nick_input", None)
    st.session_state.pop("pers_input", None)


def sync_identity():
    """昵称/性格输入框的回调：写回真正的状态字段。"""
    if st.session_state.get("nick_input"):
        st.session_state.nick_name = st.session_state.nick_input
    if st.session_state.get("pers_input") is not None:
        st.session_state.personality = st.session_state.pers_input


def fmt_metrics(m: dict) -> str:
    if not m:
        return ""
    parts = [
        f"首字 {m.get('ttft_ms', 0)} ms",
        f"总耗时 {m.get('total_ms', 0)} ms",
        f"{m.get('chars', 0)} 字",
    ]
    if m.get("attempts", 1) > 1:
        parts.append(f"重试 {m['attempts'] - 1} 次")
    return " · ".join(parts)


st.set_page_config(
    page_title="AI智能伴侣",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "基于 Streamlit、DeepSeek API 与 Ollama 的 AI 智能伴侣"},
)

init_state()

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.subheader("推理后端")
    backend_label = st.radio(
        "选择模型后端",
        list(llm.BACKENDS.values()),
        key="backend_label",
        label_visibility="collapsed",
    )
    backend = "cloud" if backend_label == llm.BACKENDS["cloud"] else "local"

    ollama_base_url = os.getenv("OLLAMA_BASE_URL", llm.DEFAULT_OLLAMA_BASE_URL)
    ollama_model = os.getenv("OLLAMA_MODEL", "")
    if backend == "local":
        ollama_base_url = st.text_input("Ollama 服务地址", value=ollama_base_url)
        ollama_model = st.text_input("本地模型名", value=ollama_model, placeholder="例如 qwen2.5")

    with st.expander("生成参数", expanded=False):
        temperature = st.slider("温度 temperature", 0.0, 2.0, 0.7, 0.1,
                                help="越高越发散，闲聊 0.7~0.9，事实问答 0.1~0.3")
        max_tokens = st.slider("最大回复长度 max_tokens", 64, 4096, 1024, 64)
        use_stream = st.checkbox("流式输出", value=True)

    st.subheader("控制面板")

    if st.button("新建会话", width="stretch", icon="✍️"):
        store.save_session(current_session_data())
        reset_to_new_session()
        st.rerun()

    st.text("会话历史")
    for name in store.list_sessions():
        col1, col2 = st.columns([5, 1])
        with col1:
            if st.button(
                name,
                icon="📂",
                key=f"load_{name}",
                width="stretch",
                type="primary" if name == st.session_state.current_session else "secondary",
            ):
                data = store.load_session(name)
                st.session_state.messages = data["messages"]
                st.session_state.nick_name = data["nick_name"]
                st.session_state.personality = data["personality"]
                st.session_state.session_name = data["session_name"]
                st.session_state.current_session = data["session_name"]
                st.session_state.pop("nick_input", None)
                st.session_state.pop("pers_input", None)
                st.rerun()
        with col2:
            if st.button("", icon="❌️", key=f"delete_{name}"):
                store.delete_session(name)
                if name == st.session_state.current_session:
                    reset_to_new_session()
                st.rerun()

    st.divider()
    st.subheader("伴侣信息")
    st.text_input("请输入昵称：", value=st.session_state.nick_name,
                  placeholder="请输入昵称", key="nick_input", on_change=sync_identity)
    st.text_area("请输入性格：", value=st.session_state.personality,
                 placeholder="请输入性格", key="pers_input", on_change=sync_identity)

# ---------------- 主区 ----------------
st.title("AI智能伴侣")
if os.path.exists("assets/9114.png_300.png"):
    st.logo("assets/9114.png_300.png")

try:
    client, model_name = llm.build_client(backend, ollama_base_url, ollama_model)
except llm.BackendError as e:
    st.error(str(e))
    st.stop()

session_display = (
    st.session_state.current_session
    or (st.session_state.session_name if st.session_state.messages else "新会话（尚未开始）")
)
st.caption(
    f"当前会话：{session_display}　|　"
    f"后端：{backend_label}　|　模型：{model_name}"
)

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.chat_message("user").write(msg["content"])
    else:
        with st.chat_message("🥰"):
            st.write(msg["content"])
            if msg.get("metrics"):
                st.caption(fmt_metrics(msg["metrics"]))
            if msg.get("error"):
                st.caption(f"⚠️ {msg['error']}")

user_input = st.chat_input("请输入您的问题：")
if user_input:
    st.chat_message("user").write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.current_session = st.session_state.session_name

    messages_payload = [
        {"role": "system",
         "content": build_system_prompt(st.session_state.nick_name, st.session_state.personality)},
        *[{"role": m["role"], "content": m["content"]} for m in st.session_state.messages],
    ]

    buffer = []
    with st.chat_message("🥰"):
        placeholder = st.empty()
        status = st.empty()

        def on_delta(text: str):
            buffer.append(text)
            placeholder.write("".join(buffer))

        def on_retry(times: int, err):
            status.caption(f"⚠️ 第 {times} 次重试（{type(err).__name__}）…")

        try:
            metrics = llm.stream_chat(
                client, model_name, messages_payload,
                on_delta=on_delta,
                temperature=temperature,
                max_tokens=max_tokens,
                use_stream=use_stream,
                on_retry=on_retry,
            )
            status.empty()
            if metrics["ttft_ms"] >= 0:
                status.caption(fmt_metrics(metrics))
            st.session_state.messages.append({
                "role": "assistant",
                "content": metrics["text"],
                "metrics": metrics,
            })
        except Exception as e:
            status.empty()
            partial = "".join(buffer)
            st.error(f"请求失败：{type(e).__name__}: {e}")
            st.session_state.messages.append({
                "role": "assistant",
                "content": partial or "（本轮没有拿到回复）",
                "error": f"{type(e).__name__}: {e}",
            })

    store.save_session(current_session_data())