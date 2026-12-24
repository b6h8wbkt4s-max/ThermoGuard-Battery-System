# ThermoGuard 电池热失控预警系统 (v2.0-thermoguard-final)

## 复现性声明

本项目所有测试结果均完全可复现。系统已通过锁定 scenarios.json 和模型版本（rf_v1），消除了运行时的随机性。任何评委按照以下指南，均可得到与验证记录中完全一致的 S1~S5 结构化判断结果。

本项目为面向锂电池安全监测场景的轻量级状态认知与多源证据分析系统。包含 RAG 防幻觉、Agent 工具调用、传统机器学习预测及 YOLO 视觉感知。

## 环境要求

- Python 3.10+
- 可联网环境（用于调用大模型 API）

## 快速复现指南（10 分钟）

### 1. 安装依赖

在根目录打开终端，创建并激活虚拟环境：

```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows
# source .venv/bin/activate # Mac/Linux

pip install -r requirements.txt
```

### 2. 配置密钥

```bash
copy .env.example .env     # Windows
# cp .env.example .env     # Mac/Linux
```

打开 .env 文件，填入你的大模型 API Key（如 DeepSeek）。

如果你需要复现端云协同（OneNET）功能，请在 .env 中一并填入 ONENET_PRODUCT_ID、ONENET_DEVICE_NAME 和 ONENET_ACCESS_KEY。如果不填，系统依然能正常运行，只是网页右上角的硬件心跳灯会显示离线。

### 3. 首次启动与数据初始化（关键）

在启动 Web 服务前，必须先运行脚本生成历史数据（336 条云端下采样环境样本）：

> 采样策略：云端正向降采样（Downsampling）——车端硬件采用高频采集，云端分析采用 30 分钟下采样，以提取宏观长周期趋势特征，避免高频噪声干扰模型。

```bash
python simulate_data.py   # 默认 --days 7 --seed 3
```

默认随机种子 `--seed 3` 固定生成 5 个扰动事件（4 个落在前 5 天训练期、1 个落在后 2 天测试期），保证训练/测试集都有 WATCH 正样本，结果完全可复现。

### 4. 生成 ML 模型（关键）

模型文件不入 Git 仓库，需由以下两个脚本从历史数据生成（先滑动窗口特征工程与时间切分，再训练 RandomForest）：

```bash
python ml_pipeline.py
python train_model.py
```

完成后应生成 models/attention_model.pkl 与 models/features.json。训练配置与指标留痕见 docs/train_report.md。

### 5. 启动 Web 服务

```bash
uvicorn main:app --reload --port 8080
```

在浏览器中访问：http://127.0.0.1:8080

### 6. 随包文件说明

- 历史数据库：运行 simulate_data.py 后自动在当前目录生成 sensor.db。
- ML 模型：由第 4 步两个脚本生成（models/attention_model.pkl）；ZIP 随包版已附带生成结果，可直接使用。
- 测试图片：已随包提供，位于 static/uploads/test_image.jpg（用于 YOLO 视觉验证）。
- 证据状态定义：docs/evidence_status.md（ok/unavailable/error 语义与完整度口径）。
- YOLO 权重：如项目根目录无 yolo11n.pt，首次调用视觉工具时系统会自动从网络下载。

## 核心功能验证流程

### 1. Agent 验证

在主控台输入“查一下明天的天气”，观察 AI 是否反问城市；输入“苏州”，查看终端是否打印真实的 [Tool Call]。

### 2. RAG 验证

询问“电池怎么消毒”，确认系统回答“资料不足”。

### 3. S5 降级验证

1. 删除或重命名 static/uploads/test_image.jpg。
2. 在网页下拉框选择 S5 并运行。
3. 观察证据完整度降至 4/6，且 AI 输出“判断受限”。

### 4. 一键验收

```bash
python verify.py          # S1~S5 结构化判断回归，默认跳过 LLM 与落库（离线可跑）
python verify.py --llm    # 追加 LLM 解释（需 .env 配置 Key 与网络）
```

## 路线 B：最小可跑模式（断网/无 Key 时）

如果评委没有配置 API Key 或网络不通，可直接运行 uvicorn main:app --reload --port 8080。此时系统的大模型解释功能会降级显示，但四大核心视图的骨架、以及 S5 场景下的“证据不足”降级逻辑依然可以正常演示，不会白屏崩溃。

## AI 协同说明

本项目由本人拆解任务架构，Claude Code 负责编写初版代码。我在调试中通过控制台报错和终端日志，对 RAG 防幻觉、Function Calling 参数约束、以及 Fail-Safe 兜底规则进行了严格的人工审查与 Prompt 纠偏。

## 排错 FAQ

**Q: OneNET 拉取报 10403 鉴权失败怎么办？**
A: 这是因为使用了旧版 API Key 方式。请在 .env 中配置正确的产品 AccessKey，系统会自动生成新版 Token 进行拉取。

**Q: 机器学习模型预测全报 NORMAL 怎么处理？**
A: 请检查 scenarios.json 中的特征是否与训练时一致，系统已通过 Fail-Safe 规则引擎对极端高温进行了强制接管兜底。
