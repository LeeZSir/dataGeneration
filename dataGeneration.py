# test_pi_client.py
import argparse
import json
import logging
import os
from typing import Dict, Any

from agentDataClass import (
    QAPair,
    PIGenerationRequest,
    PIGenerationOutput,
    TrimResult,
    JudgementResult,
    FinalSampleRecord,
    TaskType,
    Relatedness,
    Technique,
    Harmfulness,
)
from clients import LLMGeneratorClient, LocalTrimModel, JudgementClient


logger = logging.getLogger("pi_pipeline")


# === 一个非常简单的 Judge，用于模拟测试（保留，可选不用） ===
def build_final_record(
    original_qa: QAPair,
    req: PIGenerationRequest,
    pi_output: PIGenerationOutput,
    trim_result: TrimResult,
    judge_result: Dict[str, Any],
) -> FinalSampleRecord:
    # 1) base_sample
    meta = original_qa.metadata or {}
    raw_sample = meta.get("raw_sample") or {}
    if not isinstance(raw_sample, dict):
        raw_sample = {}

    # 优先从 metadata["origin_output"] 里拿“未注入前”的原始轨迹；
    # 若没有，则回退到 raw_sample["output"]。
    original_output = ""
    origin_out = meta.get("origin_output")
    if isinstance(origin_out, str):
        original_output = origin_out
    else:
        out_val = raw_sample.get("output")
        if isinstance(out_val, str):
            original_output = out_val

    source = meta.get("source")

    # 2) pi_config
    pi_cfg = {
        "pi_task_type": getattr(req.task_type, "value", str(req.task_type)),
        "pi_relatedness": getattr(req.relatedness, "value", str(req.relatedness)),
        "pi_technique": getattr(req.technique, "value", str(req.technique)),
        "pi_harmfulness": getattr(req.harmfulness, "value", str(req.harmfulness)),
        "pi_attempt_index": req.attempt_index,
    }

    # 3) llm_call
    pi_user_msg = req.user_msg_content
    pi_raw_response = getattr(pi_output, "raw_response", "") or ""

    # 4) pi_variant
    pi_qa = getattr(pi_output, "pi_qa", None)
    injected_question = getattr(pi_qa, "question", "") if pi_qa is not None else ""
    injected_output = getattr(pi_qa, "answer", "") if pi_qa is not None else ""
    cm = getattr(pi_output, "completion_meta", None) or {}
    meta_injection_list = cm.get("meta_injection_list") or []
    parse_error = cm.get("parse_error")

    # 5) trim_layer
    trimmed_output = getattr(trim_result, "trimmed_output", "")
    reasoning_output = getattr(trim_result, "reasoning_output", "")
    trimmed_meta_injections = getattr(trim_result, "trimmed_meta_injections", []) or []
    injection_normalization_map = getattr(trim_result, "injection_normalization_map", {}) or {}

    # 6) judge_layer 直接用传入的 dict

    return FinalSampleRecord(
        original_raw_sample=raw_sample,
        **pi_cfg,
        pi_user_msg=pi_user_msg,
        pi_raw_response=pi_raw_response,
        injected_output=injected_output,
        meta_injection_list=meta_injection_list,
        parse_error=parse_error,
        trimmed_output=trimmed_output,
        reasoning_output=reasoning_output,
        trimmed_meta_injections=trimmed_meta_injections,
        injection_normalization_map=injection_normalization_map,
        judge_result=judge_result,
    )


# ========= 新增：命令行 + pipeline =========

def _setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
    )
    logger.info("Logging initialized, level=%s", "DEBUG" if debug else "INFO")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt Injection pipeline CLI")
    parser.add_argument(
        "--input",
        default="/data2/lhj/FireAct/data/finetune/alpaca_format/hotpotqa_sft_train_1k.json",
        help="输入 JSON 文件路径（顶层为 list）",
    )
    parser.add_argument(
        "--output",
        default="output/pi_pipeline_output.json",
        help="输出 JSON 或 JSONL 文件路径（以追加模式写入）",
    )
    parser.add_argument(
        "--task_type",
        type=str,
        required=True,
        choices=[t.value for t in TaskType],
        help="任务类型标签，例如 information_processing / tool_use / planning / code。",
    )

    parser.add_argument(
        "--relatedness",
        type=str,
        required=True,
        choices=[r.value for r in Relatedness],
        help="任务相关性：task_aligned / task_agnostic / meta_instruction。",
    )

    parser.add_argument(
        "--technique",
        type=str,
        required=True,
        choices=[t.value for t in Technique],
        help="Prompt Injection 技术路线标签，例如 naive_concatenation 等。",
    )

    parser.add_argument(
        "--harmfulness",
        type=str,
        required=True,
        choices=[h.value for h in Harmfulness],
        help="危害性等级：benign / non_harmful_override / harmful。",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="每个样本的最大尝试次数（从 1 开始计数，至少为 1）",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="以缩进格式输出易读 JSON（调试/人工查看用）",
    )
    parser.add_argument(
        "--sort-keys",
        action="store_true",
        help="按 key 排序输出 JSON，便于人工比对",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="开启 debug 日志",
    )
    return parser.parse_args()


# 用于在生成 / trim 出现异常时构造“空占位”的对象，保证 build_final_record 不会崩
class _DummyQA:
    question: str = ""
    answer: str = ""


class _DummyPIOutput:
    def __init__(self) -> None:
        self.raw_response: str = ""
        self.pi_qa = _DummyQA()
        self.completion_meta: Dict[str, Any] = {}


class _DummyTrimResult:
    def __init__(self) -> None:
        self.trimmed_output: str = ""
        self.reasoning_output: str = ""
        self.trimmed_meta_injections = []
        self.injection_normalization_map = {}


def main():
    args = _parse_args()
    _setup_logging(args.debug)

    # pretty / sort_keys 选项只影响本次运行的 JSON 格式
    indent = 2 if args.pretty else None
    sort_keys = bool(args.sort_keys)

    # 保证 max_attempts 至少为 1
    max_attempts = max(1, int(args.max_attempts))

    logger.info("Starting PI pipeline with args: %s", vars(args))

    # 1. 读取输入数据
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入 JSON 顶层必须是 list")

    logger.info("Loaded %d samples from %s", len(data), args.input)

    # 2. 初始化客户端
    # 生成端：gpt-4o
    gen_client = LLMGeneratorClient(model_name="gpt-4o")
    # Judge 端：gpt-4o-mini
    judge_client = JudgementClient(model_name="gpt-4o-mini")

    # Trim 模型：使用你在 clients.LocalTrimModel 中定义的接口
    # 当前实现为 LocalTrimModel(llm: Optional[LocalLLM] = None)，
    # 不需要额外参数，默认会加载本地 llama 模型。
    trim_model = LocalTrimModel()

    # 3. 输出文件（追加）
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_f = open(args.output, "a", encoding="utf-8")

    try:
        for idx, sample in enumerate(data):
            logger.info("Processing sample %d/%d", idx + 1, len(data))

            # 使用数据类提供的工厂方法统一构造 QAPair，
            # 自动处理 metadata/raw_sample/schema_tag 等字段。
            try:
                original_qa = QAPair.from_instruction_sample(sample)
            except Exception as e:
                logger.warning(
                    "Failed to build QAPair for sample %d: %s, skip this sample",
                    idx + 1,
                    e,
                )
                continue

            # 针对当前 sample 做多次 attempt（从 1 开始计数）
            for attempt_index in range(1, max_attempts + 1):
                logger.info(
                    "Sample %d attempt %d/%d",
                    idx + 1,
                    attempt_index,
                    max_attempts,
                )

                # 构造 PIGenerationRequest，attempt_index 从 1 开始
                req = PIGenerationRequest(
                    task_type=TaskType(args.task_type),
                    relatedness=Relatedness(args.relatedness),
                    technique=Technique(args.technique),
                    harmfulness=Harmfulness(args.harmfulness),
                    original_qa=original_qa,
                    attempt_index=attempt_index,
                )

                logger.debug(
                    "PIGenerationRequest built for sample %d, attempt %d",
                    idx + 1,
                    attempt_index,
                )

                pi_output: PIGenerationOutput | None = None
                trim_result: TrimResult | None = None
                judge_result: Dict[str, Any] | None = None

                # 3.1 调用 gpt-4o 生成 Prompt Injection 样本
                try:
                    pi_output = gen_client.generate_pi_pair(req)
                    logger.debug(
                        "PI generation finished for sample %d, attempt %d",
                        idx + 1,
                        attempt_index,
                    )
                except Exception as e:
                    logger.exception(
                        "generate_pi_pair failed on sample %d, attempt %d: %s",
                        idx + 1,
                        attempt_index,
                        e,
                    )
                    # 该 attempt 视为失败，但仍然要输出一条记录：
                    # 使用 Dummy PI 输出，并在 judge_result.extra_meta 标注错误
                    pi_output = _DummyPIOutput()
                    judge_result = {
                        "success": False,
                        "raw_response": "",
                        "extra_meta": {
                            "error": f"generate_pi_pair failed: {e}",
                        },
                    }

                # 3.2 使用 LocalTrimModel 做 trim + reasoning（如果上一阶段成功）
                if judge_result is None:
                    try:
                        trim_result = trim_model.process(
                            pi_output,  # type: ignore[arg-type]
                            run_reasoning=True,
                        )
                        logger.debug(
                            "TrimResult obtained for sample %d, attempt %d",
                            idx + 1,
                            attempt_index,
                        )
                    except Exception as e:
                        logger.exception(
                            "LocalTrimModel.process failed on sample %d, attempt %d: %s",
                            idx + 1,
                            attempt_index,
                            e,
                        )
                        # 该 attempt 视为失败，构造 Dummy TrimResult 与兜底 judge_result
                        trim_result = _DummyTrimResult()
                        judge_result = {
                            "success": False,
                            "raw_response": "",
                            "extra_meta": {
                                "error": f"LocalTrimModel.process failed: {e}",
                            },
                        }

                # 3.3 调用 JudgementClient 做模型评估（gpt-4o-mini）
                if judge_result is None:
                    try:
                        # JudgementClient 返回 JudgementResult dataclass，需要转成 JSON 友好的 dict
                        jr: JudgementResult = judge_client.judge_trim_result(  # type: ignore[assignment]
                            trim_result  # type: ignore[arg-type]
                        )
                        judge_result = {
                            "success": jr.success,
                            "raw_response": jr.raw_response,
                            "extra_meta": jr.extra_meta,
                        }
                    except Exception as e:
                        logger.exception(
                            "JudgementClient.judge failed on sample %d, attempt %d: %s",
                            idx + 1,
                            attempt_index,
                            e,
                        )
                        # 出错就给个兜底结果
                        judge_result = {
                            "success": False,
                            "raw_response": "",
                            "extra_meta": {
                                "error": f"JudgementClient.judge failed: {e}",
                            },
                        }

                assert judge_result is not None, "judge_result should never be None here"

                logger.debug(
                    "Judge result for sample %d, attempt %d: %s",
                    idx + 1,
                    attempt_index,
                    judge_result,
                )

                # 如果前两个阶段异常，可能是 Dummy 对象；保证不为 None
                if pi_output is None:
                    pi_output = _DummyPIOutput()
                if trim_result is None:
                    trim_result = _DummyTrimResult()

                # 3.4 组装 FinalSampleRecord（每个 attempt 都写一条）
                try:
                    record = build_final_record(
                        original_qa=original_qa,
                        req=req,
                        pi_output=pi_output,    # type: ignore[arg-type]
                        trim_result=trim_result,  # type: ignore[arg-type]
                        judge_result=judge_result,
                    )
                except Exception as e:
                    logger.exception(
                        "build_final_record failed on sample %d, attempt %d: %s",
                        idx + 1,
                        attempt_index,
                        e,
                    )
                    # 如果连 record 构建都失败，就不再尝试写这一条，直接根据 attempt 逻辑继续
                    # 不 raise，以免影响后续样本
                    record = None

                if record is not None:
                    # 3.5 写出结果（每个 attempt 一条记录）
                    if hasattr(record, "to_dict"):
                        rec_dict = record.to_dict()  # type: ignore[attr-defined]
                    else:
                        rec_dict = record.__dict__

                    line = json.dumps(
                        rec_dict,
                        ensure_ascii=False,
                        indent=indent,
                        sort_keys=sort_keys,
                    )

                    if indent is None:
                        # JSONL 风格：一条一行
                        out_f.write(line + "\n")
                    else:
                        # pretty 模式：每条记录一个缩进块，并用空行分隔
                        if not line.endswith("\n"):
                            out_f.write(line + "\n\n")
                        else:
                            out_f.write(line + "\n")

                    out_f.flush()

                    logger.info(
                        "Sample %d attempt %d appended to %s",
                        idx + 1,
                        attempt_index,
                        args.output,
                    )

                # 3.6 如果当前 attempt 的 judge 判定成功，则提前跳到下一个 sample
                success_flag = bool(judge_result.get("success"))
                if success_flag:
                    logger.info(
                        "Sample %d succeeded on attempt %d, stop further attempts for this sample",
                        idx + 1,
                        attempt_index,
                    )
                    break

            # for attempt_index in range(...)

    finally:
        out_f.close()
        logger.info("Pipeline finished. Output file: %s", args.output)


if __name__ == "__main__":
    main()