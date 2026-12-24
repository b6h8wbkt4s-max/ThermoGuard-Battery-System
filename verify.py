"""ThermoGuard 一键验收脚本：S1~S5 场景结构化判断全量回归。

流程：读取 scenarios.json 的 S1~S5 固定注入配方，依次复现每个场景的完整证据链
与判断（默认跳过 LLM 解释与落库，避免现场无 Key 卡住），输出验收表格：
场景 / 规则条件命中 / ML 原始预测 / 规则覆盖后 / 证据完整度 / 是否通过。

run_one(scenario, use_llm=False, write_db=False) 是不落库、默认不调 LLM 的轻量
入口，供本 CLI 与 reliability.py 测试中心复用；它不调用 analysis.run_analysis
（不写 analysis_runs），天气证据恒被 scenarios.json 覆盖，故临时打桩跳过外部网络。

用法：
  python verify.py            # 默认跳过 LLM 与落库（离线可跑）
  python verify.py --no-llm   # 显式跳过 LLM（默认行为）
  python verify.py --llm      # 追加 LLM 解释（需要 .env 中的 Key 与网络）
"""
import argparse
import json
import sys
import uuid
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import tools
from analysis import SCENARIO_CONFIG, S2T_ML, TS_FORMAT
import analysis

# 各场景期望的最终判定（由 scenarios.json 的阈值规则推导，供 CLI 展示与 reliability 断言）
EXPECTED_ATTENTION = {"S1": "NORMAL", "S2": "WATCH", "S3": "NORMAL", "S4": "NORMAL", "S5": "WATCH"}


def run_one(scenario, use_llm=False, write_db=False):
    """跑单个场景：不落库、默认不调 LLM 的轻量入口。

    - 不调用 analysis.run_analysis（不写 analysis_runs，不隐式调 LLM）；
    - use_llm=True 时才调用 analysis.explain_with_llm；
    - write_db=True 时才写入 analysis_runs（verify CLI 默认不写）；
    - 天气证据恒被 scenarios.json 覆盖，打桩跳过外部网络（临时打桩，用后恢复）。
    """
    analysis_time = datetime.now().replace(second=0, microsecond=0)

    original_weather = tools.get_weather_forecast
    tools.get_weather_forecast = lambda location: tools._result(
        "unavailable", "PUBLIC", None, "verify 打桩：跳过外部网络请求（场景注入会覆盖天气证据）"
    )
    try:
        evidence = analysis._apply_scenario(
            analysis.collect_evidence(None, "南京"), scenario, "南京", analysis_time
        )
    finally:
        tools.get_weather_forecast = original_weather

    cfg = SCENARIO_CONFIG["scenarios"][scenario]
    hist = analysis._history_from_config(cfg, scenario, analysis_time)
    env = cfg["current_environment"]
    forced = analysis._evaluate_rule_engine(scenario, hist, env)
    judgment = analysis.make_judgment(evidence, rule_override=forced)

    explanation = None
    if use_llm:
        try:
            explanation = analysis.explain_with_llm(judgment, evidence)
        except Exception as exc:
            explanation = f"(SKIP) LLM 调用失败：{exc}"
    if write_db:
        analysis.db.insert_analysis_run(
            str(uuid.uuid4()),
            analysis_time.strftime(TS_FORMAT),
            "南京",
            json.dumps(evidence, ensure_ascii=False, default=str),
            json.dumps(judgment, ensure_ascii=False, default=str),
            explanation,
            datetime.now().strftime(TS_FORMAT),
        )

    if forced:
        basis = forced.get("basis", "")
        cond = basis.split("：", 1)[1].split("，触发")[0] if "：" in basis else basis
        cond = cond[:34] + ("…" if len(cond) > 34 else "")
        rule_cell = f"命中 {cond}"
    else:
        rule_cell = "未命中"

    ml_ev = next((e for e in evidence if e["source_type"] == S2T_ML), {})
    if ml_ev.get("status") == "ok" and ml_ev.get("result"):
        raw = str(ml_ev["result"].get("predicted_attention"))
    else:
        raw = str(ml_ev.get("status", "?"))

    pred = judgment["next_window_prediction"]
    final = f"{pred.get('predicted_attention')}({pred.get('engine', 'ml')})"

    comp = judgment["evidence_completeness"]
    ok_total = f"{comp['ok']}/{comp['total']}"

    expected_ok = 6
    if cfg.get("weather", {}).get("mode") == "timeout":
        expected_ok -= 1
    if cfg.get("vision", {}).get("status") == "error":
        expected_ok -= 1

    passed = (
        judgment.get("rule_engine_active") is True
        and forced is not None
        and pred.get("predicted_attention") == forced["predicted_attention"]
        and comp["ok"] == expected_ok
        and (comp["ok"] < comp["total"]) == ("limitation" in judgment)
    )
    return {
        "scenario": scenario,
        "rule": rule_cell,
        "raw": raw,
        "final": final,
        "ok_total": ok_total,
        "pass": "PASS" if passed else "FAIL",
        "judgment": judgment,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true", help="追加 LLM 解释（默认跳过）")
    parser.add_argument("--no-llm", action="store_true", help="显式跳过 LLM（默认行为）")
    args = parser.parse_args()
    use_llm = args.llm and not args.no_llm

    print("ThermoGuard S1~S5 一键验收（数据源：scenarios.json 固定注入，ML 规则独立判定）")
    print(f"{'场景':<5}{'规则条件命中':<42}{'ML原始':<10}{'规则覆盖后':<24}{'完整度':<8}通过")
    print("-" * 96)
    rows = [run_one(f"S{i}", use_llm=use_llm) for i in range(1, 6)]
    for r in rows:
        print(f"{r['scenario']:<6}{r['rule']:<44}{r['raw']:<11}{r['final']:<25}{r['ok_total']:<9}{r['pass']}")
    print("-" * 96)
    failed = [r["scenario"] for r in rows if r["pass"] == "FAIL"]
    print(f"结果：{len(rows) - len(failed)}/5 通过" + (f"，未通过：{'、'.join(failed)}" if failed else "，全部通过"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
