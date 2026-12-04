"""会话存取：一个会话一个 JSON 文件，放在 sessions/ 下。

文件结构：
{
  "session_name": "2026-12-04_13-58-34-123456",
  "messages": [{"role": "user"/"assistant", "content": "...", "metrics": {...}}],
  "nick_name": "小琪",
  "personality": "温柔可爱的贵州女孩"
}
"""

import json
import os
from datetime import datetime

SESSIONS_DIR = "sessions"


def new_session_name() -> str:
    """秒级时间戳不足以区分连点两次“新建会话”，补到微秒。"""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")


def _path(session_name: str) -> str:
    return os.path.join(SESSIONS_DIR, f"{session_name}.json")


def save_session(session: dict) -> None:
    """只有存在用户消息的会话才落盘，避免产生空文件。"""
    messages = session.get("messages") or []
    if not messages:
        return
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    with open(_path(session["session_name"]), "w", encoding="utf-8") as f:
        json.dump(session, f, ensure_ascii=False, indent=2)


def list_sessions() -> list:
    if not os.path.isdir(SESSIONS_DIR):
        return []
    names = [f[:-5] for f in os.listdir(SESSIONS_DIR) if f.endswith(".json")]
    return sorted(names, reverse=True)


def load_session(session_name: str) -> dict:
    with open(_path(session_name), "r", encoding="utf-8") as f:
        data = json.load(f)
    # 兼容旧版本存档：缺 metrics / nick_name / personality 时给默认值
    data.setdefault("messages", [])
    data.setdefault("nick_name", "小琪")
    data.setdefault("personality", "温柔可爱的贵州女孩")
    data["session_name"] = session_name
    return data


def delete_session(session_name: str) -> bool:
    p = _path(session_name)
    if os.path.exists(p):
        os.remove(p)
        return True
    return False