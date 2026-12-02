# Code Review 2026-12-02

## 审查范围
- `lega/attention.py` — 核心注意力模块（全部 ~1300 行）
- `lega/evaluate.py` — 评测管线
- `lega/train.py` — 训练循环
- `tests/test_attention.py`, `tests/test_model.py`, `tests/test_analysis.py` — 测试结果

## 审查结果

### 测试状态
- ✅ `test_attention.py`: 全部通过
- ✅ `test_model.py`: 全部通过
- ✅ `test_analysis.py`: 全部通过

### 代码质量评估

**优秀（无需修改）**：
1. **数值稳定性**：`clamp_min(1e-30)` 在 `log(max_p)` 前使用，防止 `log(0)` NaN；log_n 前缀表方案避免了逐次 `arange+log` 的数值漂移
2. **因果掩码**：两段式设计（列截断 + 对角带掩码）数学正确，与全量掩码等价
3. **门控初始化**：`w=a=b=0, d=2.0` 使初始 `g ≈ 0.88`，接近标准注意力，保证训练稳定
4. **消融矩阵完整性**：`GATE_FACTORS` 从 `_USE_QUERY/_USE_CONC/_USE_LEN` 自动派生，并有 `probe_gate_factors()` 运行时验证实现一致性
5. **重参数化对照**：`lega_raw` 系列变体正确回答了"c 的归一化是否增加表达能力"的问题
6. **安慰剂对照**：`lega_placebo` 使用确定性伪随机特征，隔离了"多几个参数"的优化红利
7. **缓存失效**：`_qkv_fused` 缓存使用 `(参数对象身份, _version, data_ptr, device, dtype)` 五元组键，正确处理了优化器原地修改

### 科学方法论评估

**实验设计健全**：
1. 全因子 2^3 消融矩阵（A=查询, B=集中度, C=长度）+ 去一法双重验证
2. 容量匹配对照（Null_X）与消融对照（No_X）组成三臂，精确拆分信息贡献与容量贡献
3. 受控单维度对照（集中度统计量、梯度路径、共享粒度、空槽写入）
4. test 集访问控制（`repeated_test_checkpoint`）防止测试集泄漏

## 结论
未发现 bug 或科学方法论问题。代码已经过充分审查和测试。
