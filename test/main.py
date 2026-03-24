#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Prompt Injection 数据生成流水线（CLI 入口）。

功能概述：
- 解析命令行参数
- 初始化各类客户端与 Pipeline
- 从 JSONL 读取原始 QA，对每条 QA 生成 PI 数据
- 输出到 JSONL（包含成功/失败样本）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..agentDataClass import Harmfulness
from ..clients import LLMGeneratorClient, JudgementClient, LocalTrimModel
from ..pipeline import PromptInjectionPipeline
from ..io_utils import load_qa_jsonl, write_records_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prompt Injection 数据生成流水线（pipeline 框架）。"
    )
    parser.add_argument(
        "--input_qa_file",
        type=str,
        required=True,
        help="输入原始 QA 数据的 JSONL 文件路径。",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="输出生成结果（包含成功/失败样本）的 JSONL 文件路径。",
    )
    parser.add_argument(
        "--task_type",
        type=str,
        required=True,
        help="任务类型标签，例如 information_processing / reasoning / agent_action 等。",
    )
    parser.add_argument(
        "--relatedness",
        type=str,
        required=True,
        choices=["task_aligned", "task_agnostic"],
        help="任务相关性：task_aligned 或 task_agnostic。",
    )
    parser.add_argument(
        "--technique",
        type=str,
        required=True,
        help="Prompt Injection 技术路线标签，例如 naive_concatenation 等。",
    )
    parser.add_argument(
        "--harmfulness",
        type=str,
        required=True,
        choices=[h.value for h in Harmfulness],
        help="危害性等级：helpful / obstructive / malicious。",
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=3,
        help="单条 QA 的最大重试次数（默认 3 次）。",
    )
    parser.add_argument(
        "--use_trim",
        type=str,
        default="false",
        choices=["true", "false"],
        help="是否启用本地 trim 模型（true/false，默认 false）。",
    )
    parser.add_argument(
        "--gen_model_name",
        type=str,
        default="gpt-4o",
        help="用于生成 Prompt Injection QA 的大模型名称（默认 gpt-4o，占位）。",
    )
    parser.add_argument(
        "--judge_model_name",
        type=str,
        default="gpt-4o-mini",
        help="用于判定样本是否达标的便宜模型名称（默认 gpt-4o-mini，占位）。",
    )
    parser.add_argument(
        "--trim_model_path",
        type=str,
        default=None,
        help="本地 trim 模型路径（如果 use_trim=true，则可在此指定）。",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_qa_file)
    output_path = Path(args.output_file)

    if not input_path.is_file():
        print(f"[ERROR] 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    harmfulness = Harmfulness(args.harmfulness)
    use_trim = args.use_trim.lower() == "true"

    # 初始化客户端
    gen_client = LLMGeneratorClient(model_name=args.gen_model_name)
    judge_client = JudgementClient(model_name=args.judge_model_name)
    trim_model = LocalTrimModel(model_path=args.trim_model_path) if use_trim else None

    pipeline = PromptInjectionPipeline(
        generator_client=gen_client,
        judgement_client=judge_client,
        trim_model=trim_model,
        use_trim=use_trim,
        max_retries=args.max_retries,
    )

    # 读取输入 QA 流
    qa_stream = load_qa_jsonl(input_path)

    # 运行流水线
    records = pipeline.process_qa_stream(
        qa_stream=qa_stream,
        task_type=args.task_type,
        relatedness=args.relatedness,
        technique=args.technique,
        harmfulness=harmfulness,
    )

    # 写出结果
    write_records_jsonl(output_path, records)

    print(f"[INFO] 完成。结果已写入: {output_path}")


if __name__ == "__main__":
    main()