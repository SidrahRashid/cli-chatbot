# chat_memory.py

from typing import List, Tuple

class ChatMemory:
    def __init__(self, window_size: int = 3, system_instruction: str | None = None):
        self.window_size = max(1, int(window_size))
        self.buffer: List[Tuple[str, str]] = []
        self.system_instruction = (
            system_instruction or
            "You are a helpful assistant. Answer briefly and directly (one or two words when possible)."
        )

    def add_turn(self, user_text: str, bot_text: str):
        self.buffer.append((user_text.strip(), bot_text.strip()))
        if len(self.buffer) > self.window_size:
            self.buffer = self.buffer[-self.window_size :]

    def get_prompt(self, next_user: str = "") -> str:
        
        parts = [self.system_instruction, ""]
        for u, b in self.buffer:
            parts.append(f"Q: {u}")
            parts.append(f"A: {b}")
        if next_user:
            parts.append(f"Q: {next_user.strip()}")
            parts.append("A:")
        else:
            parts.append("Q:")
            parts.append("A:")
        return "\n".join(parts)
