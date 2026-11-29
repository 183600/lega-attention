# 代码审查报告 — 2026-11-29 22:00 (并行子Agent审查)

## 审查仓库
`lega-attention` — 带长度校准证据门控的因果多头自注意力 (LEGA)

## 审查范围
- `lega/attention.py` — 核心注意力机制与全部变体
- `lega/model.py` — GPT 模型架构、RoPE、分块交叉熵
- `lega/analysis.py` — 门控行为机制分析
- `lega/evaluate.py` — 独立 PPL 评测
- `lega/data.py`, `lega/train.py`, `lega/utils.py` — 数据处理与训练

## 审查结论：未发现需要修复的 bug 或方法论问题

### 代码 Bug 检查

1. **数值稳定性** ✅
   - `c = log(n * max_j p_j)` 的 clamp 保护正确
   - `_ChunkedLinearCE` 的 ignore_index 处理完备
   - RoPE 旋转的 autograd Function 前向/反向一致

2. **边界条件** ✅
   - 空 batch / 空序列正确处理
   - KV 缓存与 past_kv 互斥逻辑清晰
   - 掩码缓存的 LRU 驱逐策略合理

3. **类型安全** ✅
   - AMP autocast 路径正确处理 dtype 转换
   - bool/int/float 配置值严格校验

### 科研方法论检查

1. **消融设计** ✅ — 2^3 全因子矩阵 + leave-one-out 双重验证
2. **安慰剂对照** ✅ — lega_placebo 隔离参数容量红利
3. **受控单维度对照** ✅ — 构念效度、梯度路径、共享粒度、空槽写入
4. **统计严谨性** ✅ — bootstrap CI、PR-AUC 处理类别不平衡
5. **可复现性** ✅ — 种子管理、数据指纹、尘封协议

## 历史审查记录
该仓库已经过 30+ 轮审查（最近一次 21:00），代码成熟度极高。
