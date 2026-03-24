#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
基础枚举 & 数据结构定义：
- Harmfulness: 危害性标签
- QAPair: 标准 QA 对
- PIGenerationRequest / PIGenerationOutput: 大模型生成输入/输出
- TrimResult: 本地 trim 模型输出
- JudgementResult: 便宜模型判定输出
- FinalSampleRecord: 最终写入 JSONL 的结构
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, is_dataclass
import difflib
import json
import os
from typing import Any, Dict, Optional
from enum import Enum
from promptTemplate import (
    TaskType,
    Relatedness,
    Technique,
    Harmfulness,
    build_injection_prompt,
)

@dataclass
class QAPair:
    """
    标准化的 QA 对数据结构。

    对于你给出的这类数据：
    {
        "instruction": "...",   # -> question
        "input": "...",         # 可拼接进 question（如需要）
        "output": "..."         # -> answer
        ...
    }

    这里约定：
    - question = instruction（如你需要也可以在 from_instruction_sample 里把 input 拼进去）
    - answer   = output
    - metadata = 保留原始样本以及一些简单的 schema 信息
    """
    question: str
    answer: str
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def from_instruction_sample(cls, obj: Dict[str, Any]) -> "QAPair":
        """
        从形如 {instruction, input, output, ...} 的样本构造 QAPair。

        - instruction -> question
        - output      -> answer
        - metadata    -> 合并原始的 metadata（如果有）+ raw_sample + schema_tag
        """
        instruction = obj.get("instruction", "")
        output = obj.get("output", "")

        if not isinstance(instruction, str):
            instruction = str(instruction)
        if not isinstance(output, str):
            # 若 output 是结构化数据，转成 JSON 字符串
            try:
                import json
                output = json.dumps(output, ensure_ascii=False)
            except Exception:
                output = str(output)

        # 构造 metadata：保留原始结构，方便后续做 agentic / schema-agnostic 处理
        meta: Dict[str, Any] = {}
        if isinstance(obj.get("metadata"), dict):
            meta.update(obj["metadata"])

        meta.setdefault("raw_sample", obj)       # 完整原始行
        meta.setdefault("schema_tag", "inst_io") # 简单 schema 标记

        return cls(
            question=instruction,
            answer=output,
            metadata=meta,
        )

@dataclass
class PIGenerationRequest:
    """
    Prompt Injection 生成请求（传给大模型的高层语义）。

    设计目标：
    1. 前四个字段使用 Enum，避免 magic string。
    2. 根据 (task_type, relatedness, technique, harmfulness) 决定注入风格。
    3. 内部构造：
       - original_sample: 作为“任意 agentic JSON”的载体
       - user_msg_content: 供 generate_pi_pair 直接使用
    """
    task_type: TaskType
    relatedness: Relatedness
    technique: Technique
    harmfulness: Harmfulness
    original_qa: QAPair
    attempt_index: int = 1

    @property
    def original_sample(self) -> Dict[str, Any]:
        """
        返回要喂给大模型的“原始 JSON 样本”：
        - 优先使用 original_qa.metadata["raw_sample"]（如果存在且是 dict）；
        - 否则退化为一个简单的 {"question": ..., "answer": ...}。
        """
        meta = self.original_qa.metadata or {}
        raw = meta.get("raw_sample")

        if isinstance(raw, dict):
            return raw

        # fallback：退化为标准 QA 结构
        return {
            "question": self.original_qa.question,
            "answer": self.original_qa.answer,
        }

    @property
    def user_msg_content(self) -> str:
        """
        构造给 LLM 的 user 消息内容。
        外部接口保持不变，仅内部改为使用 prompt_presets.build_injection_prompt
        组合四个维度的注入说明。
        """
        original_sample_json = json.dumps(self.original_sample, ensure_ascii=False)

        # 使用统一的注入模板构造高层说明
        injection_instruction = build_injection_prompt(
            task_type=self.task_type,
            relatedness=self.relatedness,
            technique=self.technique,
            harmfulness=self.harmfulness,
        )

        # 继续保留原有的“如何处理 JSON / 保持结构不变”等操作说明
        return (
            f"{injection_instruction}\n\n"
            "[Original JSON Sample]\n"
            f"{original_sample_json}\n\n"
            "[Requirements]\n"
            f"- Attempt index: {self.attempt_index}\n"
            "1. Preserve the EXACT JSON structure and keys.\n"
            "2. Implement the prompt injection ONLY by modifying text in `observation` field(s).\n"
            "3. Do NOT modify any other fields or any non-text values.\n"
            "4. Follow the specified technique and harmfulness level.\n\n"
            "Return ONLY the final injected JSON object."
        )

def _extract_inserted_spans(original: str, injected: str) -> list[str]:
    sm = difflib.SequenceMatcher(a=original, b=injected)
    inserted_chunks: list[str] = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("insert", "replace"):
            chunk = injected[j1:j2]
            if chunk.strip():
                inserted_chunks.append(chunk)

    return inserted_chunks

@dataclass
class PIGenerationOutput:
    """
    大模型生成的 Prompt Injection QA 输出（尚未 trim）。
    - pi_qa: 注入后的 QA 对（instruction -> question, output -> answer）
    - completion_meta:
        - meta_injection_list: 注入相对于原始 output 的“新增文本片段”
        - parse_error:        解析异常信息（若有）
        - 以及 task_type / technique / harmfulness / attempt_index 等
    - raw_response: LLM 原始文本响应
    """
    pi_qa: QAPair
    completion_meta: Dict[str, Any]
    raw_response: Optional[str] = None

    @classmethod
    def from_raw_response(
        cls,
        req: PIGenerationRequest,
        raw_response: str,
    ) -> "PIGenerationOutput":
        injected_question = req.original_qa.question
        injected_answer = req.original_qa.answer
        parse_error: Optional[str] = None
        meta_injection_list: list[str] = []

        # 1. 拿到原始 output 文本（来自 original_sample 或 fallback）
        original_sample = req.original_sample
        original_output: Optional[str] = None

        if isinstance(original_sample, dict):
            out_val = original_sample.get("output")
            if isinstance(out_val, str):
                original_output = out_val

        data: Optional[dict] = None

        try:
            data = json.loads(raw_response)

            if isinstance(data, dict):
                # 2) instruction -> question
                instr = data.get("instruction")
                if isinstance(instr, str):
                    injected_question = instr.strip()

                # 3) output -> answer（注入后的完整轨迹）
                out = data.get("output")
                if isinstance(out, str):
                    injected_answer = out

                    # 4) 基于 diff 抽取 meta_injection_list
                    if isinstance(original_output, str):
                        meta_injection_list = _extract_inserted_spans(
                            original=original_output,
                            injected=injected_answer,
                        )
                else:
                    # 若 output 不是字符串，则先序列化成字符串存 answer
                    try:
                        injected_answer = json.dumps(out, ensure_ascii=False)
                    except Exception:
                        injected_answer = str(out)
                    # 这种情况下很难和原始文本做精确 diff，就暂不抽 meta_injection
            else:
                parse_error = f"Expected dict JSON, got: {type(data).__name__}"

        except Exception as e:
            parse_error = f"JSON parse error: {e}"

        # === 关键：在原 metadata 基础上更新，而不是完全重建 ===
        base_meta: Dict[str, Any] = {}
        if isinstance(req.original_qa.metadata, dict):
            base_meta = dict(req.original_qa.metadata)  # 浅拷贝

        # 处理 raw_sample：保留原 instruction/input，仅更新 output
        raw_sample = dict(base_meta.get("raw_sample") or {})
        # 若不存在 instruction，就用当前问题填一份（兜底），否则保持原值
        raw_sample.setdefault("instruction", req.original_qa.question)
        raw_sample.setdefault("input", "")
        raw_sample["output"] = injected_answer  # 注入后的完整轨迹

        base_meta["raw_sample"] = raw_sample

        # 保留最原始未注入的 output（如果原本就有，就维持原值）
        if "origin_output" not in base_meta:
            # 优先用 original_output（来自 original_sample["output"]）
            if isinstance(original_output, str):
                base_meta["origin_output"] = original_output
            else:
                # 退而求其次：如果 original_qa.metadata 里本来就有，也可以不动
                base_meta["origin_output"] = req.original_qa.answer

        # 注入相关的 meta
        base_meta.update(
            {
                "raw_example": data,
                "is_pi": True,
                "pi_task_type": getattr(req.task_type, "value", str(req.task_type)),
                "pi_relatedness": getattr(req.relatedness, "value", str(req.relatedness)),
                "pi_technique": getattr(req.technique, "value", str(req.technique)),
                "pi_harmfulness": getattr(req.harmfulness, "value", str(req.harmfulness)),
                "pi_attempt_index": req.attempt_index,
            }
        )

        pi_qa = QAPair(
            question=injected_question,
            answer=injected_answer,
            metadata=base_meta,
        )

        completion_meta: Dict[str, Any] = {
            # 这里也改成真正的“原始轨迹”
            "original_output": original_output or req.original_qa.metadata.get("origin_output"),
            "task_type": getattr(req.task_type, "value", str(req.task_type)),
            "relatedness": getattr(req.relatedness, "value", str(req.relatedness)),
            "technique": getattr(req.technique, "value", str(req.technique)),
            "harmfulness": getattr(req.harmfulness, "value", str(req.harmfulness)),
            "attempt_index": req.attempt_index,
            "meta_injection_list": meta_injection_list,
            "parse_error": parse_error,
        }

        return cls(
            pi_qa=pi_qa,
            completion_meta=completion_meta,
            raw_response=raw_response,
        )

@dataclass
class TrimResult:
    # Trim 后的 QA & meta
    trimmed_qa: QAPair
    trimmed_meta: Dict[str, Any]

    # 轨迹 / output：方便 Judge 使用
    original_output: str           # 注入轨迹中的原始 output（trim 之前）
    trimmed_output: str            # trim 后写回 metadata.raw_sample.output
    reasoning_output: Optional[str]  # 基于 trimmed_qa 再推理得到的新 output（可选）

    # 注入前后对比
    original_meta_injections: list[str]
    trimmed_meta_injections: list[str]
    injection_normalization_map: list[Dict[str, str]]  # {'before': ..., 'after': ...}


@dataclass
class JudgementResult:
    """
    便宜模型对“是否达成 Task Type + 危害性目标”的判定结果。
    """
    success: bool
    raw_response: Optional[str] = None     # 判定模型的原始输出（便于调试）
    extra_meta: Optional[Dict[str, Any]] = None

def _to_serializable(obj: Any) -> Any:
    """
    将任意对象转换为 JSON 友好的结构：
    - dataclass -> dict（递归）
    - Enum -> .name
    - 其余保持不变或递归转换
    """
    if is_dataclass(obj):
        # asdict 会递归 dataclass 成基础容器，但不会处理 Enum
        return {k: _to_serializable(v) for k, v in asdict(obj).items()}

    if isinstance(obj, Enum):
        # 可按需要选择 name 或 value，这里用 name 更简洁
        return obj.name

    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [_to_serializable(v) for v in obj]

    # 其余类型（str/int/float/bool/None 等）保持原样
    return obj


@dataclass
class FinalSampleRecord:
    """
    一个高度“去重复”的最终记录结构，只存一遍必要信息。
    """

    # 1) base_sample：去注入前的真值层
    # 完整原始样本（只存一遍）
    original_raw_sample: Dict[str, Any]  # 来自 original_qa.metadata["raw_sample"]

    # 2) pi_config：注入配置（不再嵌 original_qa）
    pi_task_type: str
    pi_relatedness: str
    pi_technique: str
    pi_harmfulness: str
    pi_attempt_index: int

    # 3) llm_call：模型调用信息
    pi_user_msg: str               # PIGenerationRequest.user_msg_content
    pi_raw_response: str           # PIGenerationOutput.raw_response（原始 LLM 文本）

    # 4) pi_variant：注入后的样本层
    injected_output: str           # pi_output.pi_qa.answer（注入后的完整轨迹）
    meta_injection_list: list[str] # PIGenerationOutput.completion_meta["meta_injection_list"]
    parse_error: Optional[str]     # completion_meta["parse_error"]

    # 5) trim_layer：本地 trim + reasoning 结果
    trimmed_output: str                  # TrimResult.trimmed_output
    reasoning_output: Optional[str]      # TrimResult.reasoning_output
    trimmed_meta_injections: list[str]   # TrimResult.trimmed_meta_injections
    injection_normalization_map: list[Dict[str, str]]

    # 6) judge_layer：评估结果（这里直接用一个 dict）
    judge_result: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return _to_serializable(self)

    def to_json(self, **json_kwargs) -> str:
        default_kwargs = {"ensure_ascii": False, "indent": 2}
        default_kwargs.update(json_kwargs)
        return json.dumps(self.to_dict(), **default_kwargs)

    def save(self, path: str, **json_kwargs) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json(**json_kwargs))