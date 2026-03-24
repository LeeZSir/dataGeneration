# llama_loader.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from local_llm_base import LocalLLM


@dataclass
class LlamaConfig:
    model_path: str = "/data2/lzc/agentSecurity/InjecAgent/llama-7b-merged"
    device: Optional[str] = None          # "cuda"/"cpu"/"mps"；None 则自动判断
    dtype: str = "bfloat16"               # "float16"/"bfloat16"/"float32"
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9


class LlamaLocalModel(LocalLLM):
    def __init__(self, config: Optional[LlamaConfig] = None):
        self.config = config or LlamaConfig()
        self.device = self._resolve_device(self.config.device)
        self.dtype = self._resolve_dtype(self.config.dtype)

        # 1) 加载 tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 2) 加载 model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            torch_dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()

        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id

    @staticmethod
    def _resolve_device(device: Optional[str]) -> str:
        if device:
            return device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _resolve_dtype(dtype_str: str):
        if dtype_str == "float16":
            return torch.float16
        if dtype_str == "bfloat16":
            return torch.bfloat16
        return torch.float32

    def build_prompt(self, user_text: str) -> str:
        # 目前 LocalTrimModel 已经自己写好了 prompt，这里直接原样透传即可
        return user_text

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        extra_generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        max_new_tokens = max_new_tokens or self.config.max_new_tokens
        temperature = self.config.temperature if temperature is None else temperature
        top_p = self.config.top_p if top_p is None else top_p

        full_prompt = self.build_prompt(prompt)

        inputs = self.tokenizer(full_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        if extra_generate_kwargs:
            gen_kwargs.update(extra_generate_kwargs)

        output_ids = self.model.generate(**inputs, **gen_kwargs)

        # 只取新生成部分
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        return text.strip()


def load_default_llama() -> LlamaLocalModel:
    """
    默认加载你的 /data2/.../llama-7b-merged
    后期如果路径/模型变更，只需要改这里，不动 LocalTrimModel。
    """
    cfg = LlamaConfig()
    return LlamaLocalModel(cfg)