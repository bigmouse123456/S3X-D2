# M2 SharedRaw Phase 3 (`m2_sharedraw_phase3`)

本目录为 **CARAT 研究共享原始特征并行 M2 最后一轮系统性优化（多情绪排序 + 预测基数二阶矩 + 虚假情绪对控制）** 的独立产出目录。

- **边界与审计**：当前正式方法仍保持 `P0+D2`，冻结全部骨干、M1 与 M3 解码逻辑；本轮仅训练 5 个新增 M2 候选（`B7`–`B11` × 3 协议 × 3 种子 = 45 份新权重，全部通过 `leak=0.0` 不可见模态扰动核验）。
- **测试前封锁与透明记录**：全部 104 个静态文件（源码、协议、本地依赖、校准配置、验证选型结果、45 份权重与验证预测，不含动态日志）封存于 [LOCK.json](file:///home/lyz/CARAT_research_20261213/m2_sharedraw_phase3/LOCK.json)。注：原锁定脚本 `stage2_eval_locked_test.py` 因与 Phase 2 脚本同名触发循环导入（在读取任何测试数据之前报错退出），为严格保持已锁文件字节不变，保留原脚本与 `LOCK.json` 未做任何修改，新建零逻辑改动的 `stage2_eval_locked_test_v2.py` 通过 `importlib` 加载 Phase 2 工具函数，并在读取测试前通过 **104/104 零跳过 SHA256 校验**。
- **回顾性声明**：所有测试结果均为已有基准上的回顾性验证；跨底座均采用**同步重采样分组 Bootstrap（2,000 次，`seed=126`）**保留共享测试样本相关性。

---

## 目录索引

| 文件 | 说明 |
|---|---|
| `REPORT.md` | **完整中文实验报告**（含 Part A 6 问、Part F 10 问、最终 8 问与综合比较全表） |
| `PLAN.md` / `PROTOCOL.json` / `MODEL_DESIGN.md` | 计划、预锁协议与 `B7`–`B11` 数学公式设计 |
| `LOCK.json` | 104 个静态文件 SHA256 锁清单（104/104 零跳过校验通过） |
| `loss_gradient_audit.csv` | Section V 训练前 8 项损失与梯度数值审计 |
| `validation_screen.csv` & `selected_candidates.json` | 全九组验证集筛选结果与预锁选型（锁定 `['B7', 'B10']`） |
| `nine_cell_summary.csv` | 全九组 × `{A0_P0, B1, B4, B5, B7, B10}` × `{D0, D1, D2}` 全指标汇总 |
| `paired_bootstrap.csv` | 逐组 2,000 次配对 Bootstrap 95% CI |
| `dataset_grouped_bootstrap.csv` | **跨底座同步重采样**分组 Bootstrap（`ALL_9 / MOSEI_6 / MOSEI_U_3 / MOSEI_A_3 / M3ED_3`） |
| `m3ed_lodo.csv` | M³ED 11 部测试剧逐剧留一（LODO）敏感性 |
| `cardinality_moments.csv` & `pair_count_decomposition.csv` | 验证集与测试集预测基数二阶矩与 $\Delta\text{FalsePairs}$ 精确代数分解 |
| `multi_error_decomposition.csv` | 多情绪样本逐桶误差拆解（`0-hit / 1-hit / 2+hit / 2ndRec`） |
| `per_seed.csv` / `per_condition.csv` / `per_class.csv` / `per_pair.csv` | 逐种子、逐缺失条件、逐类别、逐情绪对明细 |
| `efficiency.csv` | 参数量、3 种子训练耗时、B1/B64 推理延迟与峰值显存 |
