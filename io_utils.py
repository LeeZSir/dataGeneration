#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
I/O 工具函数：
- load_qa_jsonl: 读取原始 QA JSONL
- write_records_jsonl: 写出 FinalSampleRecord JSONL
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable

from agentDataClass import QAPair, FinalSampleRecord


def load_qa_jsonl(path: Path) -> Iterable[QAPair]:
    """
    从 JSONL 文件加载原始 QA 对。

    默认每行结构类似：
    {
      "question": "...",
      "answer": "...",
      // 可选字段
      "metadata": {...}
    }
    """
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj: Dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"[WARN] JSON decode error at line {line_no}: {e}", file=sys.stderr)
                continue

            q = obj.get("question")
            a = obj.get("answer")
            meta = obj.get("metadata", None)

            if not isinstance(q, str) or not isinstance(a, str):
                print(
                    f"[WARN] Invalid QA format at line {line_no}, skip. "
                    f"Expected 'question' and 'answer' as strings.",
                    file=sys.stderr,
                )
                continue

            yield QAPair(question=q, answer=a, metadata=meta)


def write_records_jsonl(path: Path, records: Iterable[FinalSampleRecord]) -> None:
    """
    将 FinalSampleRecord 迭代器写入 JSONL 文件。
    """
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            # dataclass -> dict，并展开里层 dataclass
            def _to_dict(obj: Any) -> Any:
                if isinstance(obj, Enum):
                    return obj.value
                if isinstance(obj, QAPair):
                    return asdict(obj)
                if isinstance(obj, dict):
                    return {k: _to_dict(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_to_dict(v) for v in obj]
                return obj

            rec_dict = asdict(rec)
            rec_dict = {k: _to_dict(v) for k, v in rec_dict.items()}
            json_line = json.dumps(rec_dict, ensure_ascii=False)
            f.write(json_line + "\n")