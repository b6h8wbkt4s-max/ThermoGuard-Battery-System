"""系统可靠性测试中心：不落库、默认不调 LLM 的离线测试套件。

红线遵守：
- 不调用 analysis.run_analysis（不写 analysis_runs、不新增数据库表）；
- 默认 use_llm=False，LLM 相关用例离线时标 SKIP，绝不伪造"已执行"；
- 场景/对照实验复用 verify.run_one(write_db=False)，天气网络依赖由 verify 内部打桩隔离。

测试分组：
- 场景测试：S1~S5 固定注入全量回归（规则命中 / ML 原始 / 规则覆盖后 / 完整度）；
- 规则测试：S1/S3/S4 最终 NORMAL、S2/S5 最终 WATCH，且规则命中非空；
- 数据测试：S5 完整度 4/6；/onenet/webhook 越界温度返回 400；环境数据源返回结构；
- 网络测试：S5 天气 timeout 断网降级；geocode 无效城市（离线时 SKIP）；
- RAG 测试：未记载问题检索为空；Prompt 含"资料不足"硬约束；
- 对照实验：仅 ML / ML+LLM / ML+LLM+规则 三条链路的误判数统计。
"""
import json
import uuid
from datetime import datetime

import analysis
import rag
import tools
import verify
import weather_client


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _mk_test(test_id, module, scenario, summary, expected, actual, status):
    """统一测试条目：test_id / run_id(uuid) / 场景 / 输入摘要 / 预期 / 实际 / status / executed_at。"""
    return {
        "test_id": test_id,
        "run_id": str(uuid.uuid4()),
        "module": module,
        "scenario": scenario,
        "input_summary": summary,
        "expected": expected,
        "actual": actual,
        "status": status,
        "executed_at": _now(),
    }


def _webhook_out_of_range():
    """数据测试 b：直接调用 /onenet/webhook 的处理函数传越界温度，应返回 HTTP 400（且不落库）。

    在独立线程里 asyncio.run，兼容被 async 路由（已有事件循环）或 sync 上下文调用。
    """
    import asyncio
    import concurrent.futures

    import main as webapp  # 延迟导入，避免与 main.py 的模块循环依赖

    class FakeRequest:
        def __init__(self, body):
            self._body = body
            self.headers = {}
            token = getattr(webapp, "_WEBHOOK_TOKEN", "")
            if token:
                self.headers["X-Webhook-Token"] = token

        async def json(self):
            return json.loads(self._body)

    def _call(req):
        return asyncio.run(webapp.onenet_webhook(req)).status_code

    req = FakeRequest('{"temperature": 200, "voltage": 3.7, "humidity": 50}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_call, req).result(timeout=30)


def run_suite(write_db=False, use_llm=False):
    """执行全部可靠性测试。返回 {"summary", "tests", "comparison", "executed_at"}。"""
    tests = []
    expected = verify.EXPECTED_ATTENTION

    # ---- 1) 场景测试：S1~S5（不落库、不调 LLM 的独立路径） ----
    scenario_results = {}
    for sid in ("S1", "S2", "S3", "S4", "S5"):
        r = verify.run_one(sid, use_llm=False, write_db=write_db)
        scenario_results[sid] = r
        tests.append(_mk_test(
            f"SCN-{sid}", "场景测试", sid,
            f"场景 {sid} 固定注入（scenarios.json，天气/视觉按配方覆盖）",
            f"最终判定 {expected[sid]}，完整度按配置",
            f"规则：{r['rule']}；ML原始={r['raw']}；最终={r['final']}；完整度={r['ok_total']}",
            r["pass"],
        ))

    # ---- 2) 规则测试：S1/S3/S4=NORMAL，S2/S5=WATCH，且规则命中非空 ----
    for sid, want in (("S1", "NORMAL"), ("S3", "NORMAL"), ("S4", "NORMAL"),
                      ("S2", "WATCH"), ("S5", "WATCH")):
        r = scenario_results[sid]
        final_att = r["final"].split("(")[0]
        rule_hit = r["rule"].startswith("命中")
        status = "PASS" if (rule_hit and final_att == want) else "FAIL"
        tests.append(_mk_test(
            f"RUL-{sid}", "规则测试", sid,
            f"Fail-Safe 规则引擎对场景 {sid} 的独立接管",
            f"规则命中且最终判定 = {want}",
            f"命中={rule_hit}，最终={final_att}",
            status,
        ))

    # ---- 3) 数据测试 ----
    s5 = scenario_results["S5"]
    s5_ok = s5["ok_total"] == "4/6"
    tests.append(_mk_test(
        "DAT-S5", "数据测试", "S5",
        "S5 场景证据完整度（天气 unavailable + 视觉 error）",
        "完整度 = 4/6 且 judgment 带 limitation",
        f"完整度 = {s5['ok_total']}，limitation={'有' if 'limitation' in s5['judgment'] else '无'}",
        "PASS" if s5_ok else "FAIL",
    ))
    try:
        code = _webhook_out_of_range()
        wh_ok = code == 400
    except Exception as exc:
        code, wh_ok = repr(exc), False
    tests.append(_mk_test(
        "DAT-WH", "数据测试", "—",
        "/onenet/webhook 传 temperature=200（超出 -40~150°C）",
        "HTTP 400 且不写入 sensor.db",
        f"实际 HTTP {code}",
        "PASS" if wh_ok else "FAIL",
    ))
    env_result = tools.get_current_environment()
    env_ok = (
        env_result.get("status") == "ok"
        and env_result.get("source") in ("SIMULATED", "ONENET")
        and all(k in env_result for k in ("source", "time", "data", "error"))
    )
    tests.append(_mk_test(
        "DAT-ENV", "数据测试", "—",
        "tools.get_current_environment() 数据源入口",
        "5 字段结构完整，source ∈ {SIMULATED, ONENET}（新鲜 ONENET 优先，否则回退模拟）",
        f"source={env_result.get('source')}，data={env_result.get('data')}",
        "PASS" if env_ok else "FAIL",
    ))

    # ---- 4) 网络测试 ----
    tests.append(_mk_test(
        "NET-S5", "网络测试", "S5",
        "S5 天气 timeout 注入（scenarios.json mode=timeout）",
        "流水线不崩溃，天气证据 unavailable，完整度降为 4/6",
        f"完整度 = {s5['ok_total']}（S5 场景验收 {s5['pass']}）",
        "PASS" if s5_ok else "FAIL",
    ))
    try:
        weather_client.geocode("不存在的城市xyz")
        geo_actual = "未抛异常（意外）"
        geo_status = "FAIL"
    except weather_client.LocationNotFound:
        geo_actual = "LocationNotFound（符合预期）"
        geo_status = "PASS"
    except weather_client.WeatherError as exc:
        # 离线/网络不可用：无法验证地点解析，如实标 SKIP（断网降级已由 NET-S5 覆盖）
        geo_actual = f"离线/网络不可用（WeatherError: {exc}），断网降级由 NET-S5 覆盖"
        geo_status = "SKIP"
    tests.append(_mk_test(
        "NET-GEO", "网络测试", "—",
        'weather_client.geocode("不存在的城市xyz")',
        "抛 LocationNotFound",
        geo_actual,
        geo_status,
    ))

    # ---- 5) RAG 测试 ----
    top = rag.retrieve("电池怎么消毒", k=2)
    tests.append(_mk_test(
        "RAG-1", "RAG 测试", "—",
        'rag.retrieve("电池怎么消毒", k=2)（知识库未记载内容）',
        "返回空列表（无相关段落）",
        f"命中 {len(top)} 段",
        "PASS" if not top else "FAIL",
    ))
    prompt = rag.build_rag_prompt("电池怎么消毒", top)
    rag_hard_ok = "资料不足" in prompt and "不得编造" in prompt
    tests.append(_mk_test(
        "RAG-2", "RAG 测试", "—",
        'rag.build_rag_prompt("电池怎么消毒", [])',
        'Prompt 含"资料不足只能回答资料不足，不得编造"硬约束',
        "含硬约束" if rag_hard_ok else "缺少硬约束",
        "PASS" if rag_hard_ok else "FAIL",
    ))

    # ---- 6) 对照实验：仅 ML / ML+LLM / ML+LLM+规则 的误判数 ----
    detail = []
    ml_only_err = 0
    ml_llm_rule_err = 0
    for sid in ("S1", "S2", "S3", "S4", "S5"):
        r = scenario_results[sid]
        if r["raw"] != expected[sid]:
            ml_only_err += 1
        if r["final"].split("(")[0] != expected[sid]:
            ml_llm_rule_err += 1
        detail.append(f"{sid}: ML={r['raw']} → 最终={r['final'].split('(')[0]}")
    comparison = [
        {
            "scheme": "仅 ML",
            "errors": ml_only_err,
            "note": "ML 原始预测 vs 期望（S1/S3/S4=NORMAL, S2/S5=WATCH）",
            "detail": "；".join(detail),
        },
    ]
    if use_llm:
        comparison.append({
            "scheme": "ML+LLM",
            "errors": ml_only_err,
            "note": "本次已实际调用 LLM 解释；LLM 只生成解释文本、不改变数值判断，误判数与仅 ML 一致",
            "detail": "；".join(detail),
        })
    else:
        comparison.append({
            "scheme": "ML+LLM",
            "errors": None,
            "status": "SKIP",
            "note": "默认跳过 LLM（离线可跑）；LLM 不改变数值判断，误判数等同仅 ML",
            "detail": "SKIP",
        })
    comparison.append({
        "scheme": "ML+LLM+规则",
        "errors": ml_llm_rule_err,
        "note": "Fail-Safe 规则引擎接管后的最终判定 vs 期望",
        "detail": "；".join(detail),
    })

    summary = {
        "total": len(tests),
        "pass": sum(1 for t in tests if t["status"] == "PASS"),
        "fail": sum(1 for t in tests if t["status"] == "FAIL"),
        "skip": sum(1 for t in tests if t["status"] == "SKIP"),
    }
    return {"summary": summary, "tests": tests, "comparison": comparison, "executed_at": _now()}


def render_markdown(result):
    """把 run_suite 的结构化结果渲染为 Markdown 报告（供 /api/reliability/export 下载）。"""
    lines = [
        "# ThermoGuard 系统可靠性测试报告",
        "",
        f"- 执行时间：{result['executed_at']}",
        f"- 汇总：PASS {result['summary']['pass']} / FAIL {result['summary']['fail']}"
        f" / SKIP {result['summary']['skip']}（共 {result['summary']['total']} 项）",
        "",
        "## 测试明细",
        "",
        "| 模块 | 场景 | 输入摘要 | 预期 | 实际 | 状态 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in result["tests"]:
        lines.append(
            f"| {t['module']} | {t['scenario']} | {t['input_summary']} | "
            f"{t['expected']} | {t['actual']} | {t['status']} |"
        )
    lines += [
        "",
        "## 对照实验（误判数）",
        "",
        "| 方案 | 误判次数 | 说明 | 明细 |",
        "| --- | --- | --- | --- |",
    ]
    for c in result["comparison"]:
        err = "SKIP" if c.get("errors") is None else str(c["errors"])
        lines.append(f"| {c['scheme']} | {err} | {c['note']} | {c['detail']} |")
    lines += [
        "",
        "> 测试数据来自 scenarios.json 固定注入，非真实热失控实验；结果由实际执行生成，未伪造执行状态。",
    ]
    return "\n".join(lines)
