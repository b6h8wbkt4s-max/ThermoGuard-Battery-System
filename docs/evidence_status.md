# 证据状态定义（evidence_status）

B07 统一分析流水线中，每条证据记录（source_type：B01_STATE / B02_HISTORY / B03_WEATHER / B04_KNOWLEDGE / B06_ML_PREDICT / B06_VISION）都必须带 `status` 字段，语义如下：

| status | 含义 | 典型场景 |
| --- | --- | --- |
| `ok` | 有效：工具成功执行并返回可用结果 | 正常取数 |
| `unavailable` | 依赖不可用：外部服务/文件临时不可用（网络超时、模型文件缺失） | 天气 API 断网、YOLO 权重缺失 |
| `error` | 工具失败：本地执行错误（参数非法、图片不存在、内部异常） | S5 图片缺失、历史查询异常 |

完整度口径：**证据完整度 = ok 数量 / 证据总数（6）**。

当完整度未达 100%（存在 unavailable 或 error 证据）时，judgment 顶层写入 `limitation` 字段，声明"本次判断受限，结论仅供参考"；LLM 解释也被硬性要求以「本次判断受限」结尾，且不得编造缺失证据的结论。

S1~S5 各场景的期望完整度由 scenarios.json 固定注入决定：S1~S4 = 6/6，S5 = 4/6（B03 天气 timeout + B06 视觉 error），可用 `python verify.py` 一键核对。
