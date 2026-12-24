# ML 训练流水线留痕报告（train_report）

## 本次训练配置

| 项 | 值 |
| --- | --- |
| 数据生成 | `python simulate_data.py`（--days 7 --interval-minutes 30 --seed 3） |
| 样本总量 | 336 条（30 分钟云端下采样） |
| 扰动事件 | 5 个：4 个落在前 5 天训练期、1 个（+5.5°C）落在后 2 天测试期，幅度 2~8°C |
| 特征窗口 / 标签窗口 | 过去 6 点（3 小时）/ 未来 4 点（2 小时） |
| WATCH 阈值 | 3.5 °C（未来 2 小时温度偏离当前 ≥ 3.5°C） |
| 时间切分 | 前 5 天训练 / 后 2 天测试（跨边界窗口直接丢弃，无时间泄漏） |
| 训练集 | 232 行（NORMAL=207, WATCH=25） |
| 测试集 | 86 行（NORMAL=77, WATCH=9） |
| 模型 | RandomForest（n_estimators=200, random_state=42, class_weight=balanced） |

## 模型指标（测试集）

| 模型 | accuracy | WATCH recall | WATCH F1 |
| --- | --- | --- | --- |
| 朴素基线（全猜 NORMAL） | 0.895 | 0.000 | 0.000 |
| 随机森林（class_weight=balanced） | 0.860 | 0.111 | 0.143 |

混淆矩阵（行=真实，列=预测）：

- 真实 NORMAL：73 判 NORMAL / 4 判 WATCH
- 真实 WATCH：8 判 NORMAL / 1 判 WATCH

## 说明

- 测试集 WATCH 正样本仅 9 个，召回/精确率波动大、置信区间宽；线上系统决策不依赖 ML 单独输出，由 analysis.py 的 Fail-Safe 规则引擎兜底（S1~S5 场景演示走 scenarios.json 固定注入，与本流水线随机数据无关，不受本次改动影响）。
- class_weight="balanced" 使随机森林不再与"全猜 NORMAL"朴素基线完全重合（基线 recall=0，随机森林 recall>0 且真实预测出 WATCH）。
- 本次留痕训练输出到 ml_data/model_out/，未覆盖 models/attention_model.pkl（线上锁定的 rf_v1 旧模型）。
