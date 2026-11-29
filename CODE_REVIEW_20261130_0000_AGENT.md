# 代码审查报告 2026-11-30 00:00（千问Go! 审查）

## 审查范围
- 核心模块：`lega/attention.py`, `lega/model.py`, `lega/train.py`, `lega/data.py`
- 统计分析：`lega/analysis.py`, `lega/bayes.py`, `lega/equivalence.py`, `lega/utils.py`
- 数据验证：`lega/datacheck/`, `lega/preflight.py`
- 复现性：`lega/repro.py`, `lega/bootstrap.py`

## 审查结论：无发现问题

### 代码质量评估

1. **注意力机制实现**（attention.py）：
   - RoPE 旋转位置编码实现正确，使用 `_RoPERotate` autograd.Function 优化反向传播
   - 因果掩码缓存机制（`_MASK_CACHE`）设计合理，有 LRU 驱逐策略和内存上限
   - 集中度统计 `c = log(n * max_j p_j)` 使用 `clamp_min(1e-30)` 防止 log(0)
   - 安慰剂证据 `_placebo_evidence` 使用确定性哈希函数，不消耗全局 RNG
   - 门控因子探针 `probe_gate_factors` 确保元数据与实际前向一致

2. **统计分析方法**（bayes.py, equivalence.py, utils.py）：
   - Student-t 分布 p 值使用不完全 Beta 函数计算，无 scipy 依赖，数值稳定性好
   - 大自由度正确退化到正态近似，避免 `df/(df+t²)` 的浮点舍入问题
   - 贝叶斯因子使用 JZS 模型，网格积分，边界条件处理完善
   - TOST 等价性检验使用 SESOI 阈值，多重比较校正（Holm）已实现
   - Bootstrap 置信区间和符号翻转置换检验作为小样本稳健性补充

3. **训练流程**（train.py）：
   - NaN 排查路径完善，递归统计非有限元素
   - 验证集评测使用 fp64 累加器，防止 fp32 抵消误差
   - 窗口评估边界条件正确处理（off-by-one 已消除）

4. **数据管线**（data.py）：
   - 防泄露约定严格：先划分再编码，字符级词表只在 train 上拟合
   - 缓存协议版本号控制（v8），逻辑变更时强制重建
   - 近重复去污染、分布漂移检测、文档边界审计完备

5. **科研方法论**：
   - 全因子消融矩阵（2^3）设计严谨，包含 leave-one-out 和容量匹配对照
   - 参数化稳健性检验（raw vs normalized）防止同义反复
   - 重参数化分析明确声明 c 不增加表达能力，只改变优化几何

### 测试验证
- `test_dependency_conformance` 中的一个测试失败（PyTorch 版本不匹配冻结 pin），
  属于环境配置问题而非代码 bug。

## 结论
代码质量极高，经过多轮审查迭代。统计方法、注意力实现、训练流程和科研方法论均正确无误。无需修改。
