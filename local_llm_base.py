# local_llm_base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class LocalLLM(ABC):
    """
    抽象基类：所有本地/可本地调用的 LLM 都实现这个接口。
    这样 LocalTrimModel 完全不关心底层是 Llama2、GPTQ、还是别的什么。
    """

    @abstractmethod
    def __call__(
        self,
        prompt: str,
        *,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        extra_generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        ...