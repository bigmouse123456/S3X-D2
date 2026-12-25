# M2 SharedRaw Phase 3 模型与损失设计 (`MODEL_DESIGN.md`)

## 1. 统一 M2 架构（完全继承 Phase 2，零新增推理参数）
所有新增候选（`B7`–`B11`）均严格复用 `m2_sharedraw_phase2/m2_models.py` 中的 `FlexibleParallelM2`：
- **输入**：共享原始均值池化特征（MOSEI_U/A: `T=768, A=74, V=35`；M³ED: `T=768, A=342, V=1024`）及严格过去无重叠历史图（$K \le 2$，当前句与历史句使用相同缺失模态掩码）。
- **编码与残差**：`hidden=128`、训练集类别先验偏置 `prior_logit`、显式历史 logits 差值 `(s_past - s_curr) + 0.5 * ctx_delta`、零初始化逐标签静态门控 `gate`。
- **推理阶段**：与 `B1/B4/B5` **100% 相同**，参数量完全不变（MOSEI 182,098；M³ED 343,317），零新增推理层或人工阈值。

## 2. 五组新增候选损失函数（全部系数训练前固定）

设单样本输出 logits 为 $z_i \in \mathbb{R}^L$，边际概率 $p_i = \sigma(z_i)$，真实标签 $y_i \in \{0,1\}^L$，$K_i = \sum_l y_{i,l}$，模态可用性掩码 $m_i \in \{0,1\}^3$，$r_i = \sum_{c=1}^3 m_{i,c}$。

### 2.1 `B7`：Light Weighted MultiRank
$$w_i = 1 + 0.25\,\mathbb{I}(K_i \ge 2), \quad \mathcal{L}_{\mathrm{B7}} = \frac{\sum_i w_i\,\mathrm{BCE}_i}{\sum_i w_i} + 0.1\,\mathcal{L}_{\mathrm{MultiRank}}$$
动机：在 `B4`（$w_i=1$）与 `B5`（$w_i=1+0.5\,\mathbb{I}(K_i\ge 2)$）之间取轻度加权折中。

### 2.2 `B8`：Missing-Aware MultiRank
$$\gamma_i = 1 + 0.5\,\mathbb{I}(r_i = 1), \quad \mathcal{L}_{\mathrm{B8}} = \mathrm{BCE} + 0.1\,\frac{\sum_{i\in \mathcal{V}} \gamma_i\,\mathrm{Rank}_i}{\sum_{i\in \mathcal{V}} \gamma_i}$$
其中 $\mathcal{V} = \{i : K_i \ge 2 \land K_i < L\}$，不针对任何特定模态或底座设特权规则，仅对单模态（$r_i=1$）难例统一提升多正例排序权重。

### 2.3 `B9`：Pair-Count Auxiliary Supervision
定义连续可微的预测情绪对数量代理（概率乘积之和，**明确不假定其等于真实条件联合概率**）：
$$\hat{C}_i = \sum_{a<b} p_{i,a} p_{i,b} = \frac{1}{2}\!\left[\left(\sum_a p_{i,a}\right)^2 - \sum_a p_{i,a}^2\right], \quad C_i^{\mathrm{true}} = \frac{K_i(K_i-1)}{2}$$
$$\mathcal{L}_{\mathrm{count}} = \mathrm{mean}\!\left(\mathrm{SmoothL1}(\hat{C}_i, C_i^{\mathrm{true}};\,\beta=1.0)\right), \quad \mathcal{L}_{\mathrm{B9}} = \mathrm{BCE} + 0.1\,\mathcal{L}_{\mathrm{count}}$$

### 2.4 `B10`：MultiRank + Pair Count（本轮最高优先级）
$$\mathcal{L}_{\mathrm{B10}} = \mathrm{BCE} + 0.1\,\mathcal{L}_{\mathrm{MultiRank}} + 0.1\,\mathcal{L}_{\mathrm{count}}$$
动机：`MultiRank` 拉升样本内真实正类排序，`PairCount` 约束组合基数二阶矩，检验排序与数量监督的互补性。

### 2.5 `B11`：One-Sided Pair Excess Penalty
$$e_i = \mathrm{ReLU}(\hat{C}_i - C_i^{\mathrm{true}}), \quad \mathcal{L}_{\mathrm{excess}} = \mathrm{mean}\!\left(\mathrm{SmoothL1}(e_i, 0;\,\beta=1.0)\right)$$
$$\mathcal{L}_{\mathrm{B11}} = \mathrm{BCE} + 0.1\,\mathcal{L}_{\mathrm{MultiRank}} + 0.1\,\mathcal{L}_{\mathrm{excess}}$$
动机：仅惩罚预测情绪对超量部分，避免对称惩罚压低真实多情绪样本召回。
