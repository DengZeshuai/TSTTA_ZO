# TPA 在线可学习原型方案与实验记录（2026-08-26）

## 1. 本轮目标

在冻结的 16 个 source prototypes 之外保留最多 16 个 online prototypes。旧的
`mean(q) + mean(v)` 仍作为对照；新方法把一个候选 `(k_c, v_c)` 当作临时可学习参数，
用 delayed labels 直接优化预测 MSE。当前版本不使用 prototype gate，不更新 query
投影器，主版本在在线槽满后按 replay 收益替换原型，并且不重置 frequency adapter。

新功能通过独立配置开启，默认配置保持旧行为，因此原有 `scripts/coba_0408` 和已有
`tpa_0727` 命令不受影响。

## 2. 最终实现语义

### 2.1 统一检索

source 与已接纳 online 原型进入同一个 softmax：

```text
M_t = M_source union M_online
alpha_n = softmax_n(10 * cosine(q_t, k_n))
Y_memory = Y_base + sum_n(alpha_n * v_n)
Y_final = Y_memory + Delta_frequency
```

统一库中的 source/online value 必须具有同一种语义。因此新模式的在线 value 目标是：

```text
v_target = Y_gt - Y_base
```

不能再使用旧分开检索路径的 `Y_gt - Y_base - Delta_source`；否则 unified softmax 会把
source correction 重复计入。

### 2.2 候选初始化

对当前已有完整标签的批次，枚举每个观测样本的真实 `(q_i, residual_i)`：

```text
k_i = normalize(q_i)
v_i = Y_gt_i - Y_base_i
```

每个样本原型都临时加入“冻结 source + 已保存 online”库，并在整个当前批次上计算
MSE。选择整批 MSE 最低的样本，而不是对 query/residual 求平均：

```text
i_star = argmin_i MSE(B_train; M_t union {(q_i, residual_i)})
k_c(0) = q_i_star
v_c(0) = residual_i_star
```

这里的“最小 MSE”是候选原型作用于整个候选训练批次后的 MSE，不是单个样本自身的
base MSE。

### 2.3 仅优化候选 k/v

临时冻结：forecasting backbone、query projector、frequency adapter、source prototypes、
已保存 online prototypes。仅使用 Adam 优化 `k_c` 和 `v_c`：

```text
steps = 10
prototype_lr = 0.01
loss = MSE(Y_base + retrieve_unified(q; M_t union {p_c}), Y_gt)
```

每一步后重新 L2-normalize key。当前 10 步和 0.01 是初始实验值，后续分别做步数与
学习率消融；它们与 source prototype 的离线学习率、frequency adapter 在线学习率是
三个不同的超参数。

### 2.4 历史 replay 准入

当前批次只训练候选，不能同时验证候选。使用候选产生之前已经存在的历史 anchors：

```text
L_old = MSE(R_history; M_t)
L_new = MSE(R_history; M_t union {p_c})
```

仅当 `L_new < L_old` 时正式入库。第一批没有历史 anchors，候选必定不入库；该批样本
随后进入 anchor buffer，供下一批候选验证。这样不增加阈值，也避免候选只在训练自身
的几个时间点上有效。

主版本在 online bank 填满后，将候选与 16 个旧原型组成 17 个槽位，找到 key 最相似的一对，分别尝试删除其中一个，并以整个历史 replay buffer 的 MSE 选择是否替换。`no_replace` 版本只作为累计知识消融。

## 3. 与旧方案的隔离

新逻辑只在以下组合中启用：

```yaml
TTA.TPA.DISTILL_MODE: optimized
TTA.TPA.BANK_MODE: source_online
TTA.TPA.UNIFIED_RETRIEVAL_ENABLED: true
TTA.TPA.HISTORICAL_REPLAY_ONLY: true
TTA.TPA.ONLINE_GATE_ENABLED: false
TTA.TPA.REPLACEMENT_ENABLED: true  # 主版本；no_replace 消融为 false
TTA.TPA.PROTOTYPE_OPT_STEPS: 10
TTA.TPA.PROTOTYPE_OPT_LR: 0.01
```

默认 `UNIFIED_RETRIEVAL_ENABLED=false`、`HISTORICAL_REPLAY_ONLY=false`，所以旧的
source/online 分支、gate、delayed admission、replacement 和 CoBA 路径均保持原状。

## 4. 代码位置

- `config.py`：新增 unified、historical-only、optimization steps/LR 配置。
- `tta/coba.py`：把 unified 开关传给 `TPAPrototypeAdapter`。
- `tta/tpa_memory.py`：统一推理、候选枚举初始化、10 步优化、历史 replay 准入。
- `tta/tpa.py`：构造 memory、结果命名及状态持久化。
- `scripts/tpa_0727/run_etth_long_memory.sh`：新增 mean-unified 与 optimized-unified 命令。
- `tests/test_tpa_memory.py`：覆盖统一 softmax、value 语义、初始化、优化及历史准入。

## 5. 运行命令

PatchTST-H720，H1 到 H2：

```bash
RESULT_ROOT=./results/tpa_optimized_prototype_0826 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 GPU_ID=1 MODEL=PatchTST PRED_LEN=720 PROTOTYPE_OPT_STEPS=10 PROTOTYPE_OPT_LR=0.01 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_optimized_unified_replace
```

PatchTST-H720，H2 到 H1：

```bash
RESULT_ROOT=./results/tpa_optimized_prototype_0826 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 GPU_ID=1 MODEL=PatchTST PRED_LEN=720 PROTOTYPE_OPT_STEPS=10 PROTOTYPE_OPT_LR=0.01 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh2 ETTh1 tpa_optimized_unified_replace
```

简单平均但采用同一个 unified/replay 框架的公平对照：

```bash
RESULT_ROOT=./results/tpa_optimized_prototype_0826 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 GPU_ID=1 MODEL=PatchTST PRED_LEN=720 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_mean_unified_no_replace
```

只调整候选优化参数时设置环境变量，不改变 source 或 frequency adapter 学习率：

```bash
PROTOTYPE_OPT_STEPS=20 PROTOTYPE_OPT_LR=0.005 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_optimized_unified_replace
```

## 6. 验证结果

代码验证：

- `python -m py_compile`：通过。
- `bash -n scripts/tpa_0727/run_etth_long_memory.sh`：通过。
- 全部本地测试 `pytest -q`：23 passed。

PatchTST-H720 使用相同 checkpoint、source prototype 离线学习率和 frequency adapter
在线学习率。`overall` 是 train、val、test 长流按样本数加权的 MSE。

### 6.1 H1 到 H2

| 方法 | overall | train | val | test |
|---|---:|---:|---:|---:|
| frequency only | 0.674760 | 0.822216 | 0.464385 | 0.371201 |
| source only | 0.676018 | 0.821374 | 0.475354 | 0.370062 |
| 旧 separate mean online | 0.673918 | 0.825157 | 0.452433 | 0.368280 |
| mean unified, no replace | 0.747131 | 0.892005 | 0.530348 | 0.458978 |
| optimized unified, no replace | 0.785643 | 0.924496 | 0.574208 | 0.513131 |
| optimized unified, replace | 0.797388 | 0.955875 | 0.602123 | 0.440271 |

### 6.2 H2 到 H1

| 方法 | overall | train | val | test |
|---|---:|---:|---:|---:|
| frequency only | 0.644762 | 0.657379 | 0.518722 | 0.726823 |
| source only | 0.642988 | 0.656824 | 0.528867 | 0.708887 |
| 旧 separate mean online | 0.644809 | 0.657268 | 0.529447 | 0.716745 |
| mean unified, no replace | 0.835116 | 0.903224 | 0.611657 | 0.821190 |
| optimized unified, no replace | 0.762453 | 0.814953 | 0.584701 | 0.757222 |
| optimized unified, replace | 0.812141 | 0.823226 | 0.689597 | 0.896048 |

### 6.3 候选与替换统计

- H1 到 H2 replacement：344 个候选，43 次接纳，其中 27 次为满库替换；平均候选训练
  MSE 从 0.445656 降到 0.432736。
- H2 到 H1 replacement：460 个候选，36 次接纳，其中 20 次为满库替换；平均候选训练
  MSE 从 0.636005 降到 0.619423。

因此 10 步优化确实降低了当前批次训练 MSE，历史 replay 也确实批准了多次替换；性能差
不能归因于“没有训练成功”或“槽满后没有更新”。问题是当前批次和 64 个多样性 anchors
上的局部收益没有泛化到整个长流。

### 6.4 主要诊断

最终 replacement bank 的统计为：

| 方向 | online 到 source 的平均最大 cosine | source value RMS | online value RMS | RMS 比值 |
|---|---:|---:|---:|---:|
| H1 到 H2 | 0.7091 | 0.06393 | 0.78249 | 12.24x |
| H2 到 H1 | 0.6676 | 0.03554 | 1.16921 | 32.90x |

这解释了 unified/no-gate 的主要风险：online key 与 source key 足够相似，会从统一 softmax
中取得不可忽略的权重；同时 online value 的幅值比 source value 大 12 到 33 倍。即使
online 权重不占多数，也可能主导 correction。优化候选解决了 mean key/value 混合问题，
但没有解决“统一归一化重分配 source 权重”和“online value 尺度过大”两个问题。

replacement 在小 replay 上每次都要求严格改善，却仍可能删除对长流其他区域有效的槽位。
H1 到 H2 的 replacement test MSE 比 no-replace 好，但 train/val 更差；H2 到 H1 三个
split 均未获得稳定收益。这说明当前 64 anchors 不是全流风险的充分代理。

## 7. 新原型的触发建议

当前 replacement 主版本在每个完整 delayed-label 批次都生成并优化候选。online bank
满后保持 16 个槽位，候选通过一进一出更新，并不是 FIFO；anchor buffer 也不是 FIFO，
而是最近相似对中的容易样本淘汰。

为了减少满库后的计算，同时不增加阈值，下一版建议使用两级 loss trigger：

1. delayed labels 到达后计算当前库批次损失 `L_current`；
2. 只运行当前已有的候选样本枚举，得到最佳未优化候选 `L_init_best`；
3. 仅当 `L_init_best < L_current` 时执行 10 步优化，否则跳过；
4. 优化后继续由历史 replay MSE 决定接纳或替换。

该触发直接回答“现有库是否遗漏了当前批次可复用的 correction”，不需要 novelty、loss
突变幅度或固定周期阈值。它只节省无潜力候选的反向优化，不能单独解决 value 尺度和
unified-softmax 干扰。

## 8. 下一步优先级

1. 暂不先扫 optimization steps/LR：当前 10 步已经稳定降低训练损失，主要矛盾不是优化
   不收敛。
2. 先加入上述无阈值 loss prefilter，降低满库后的候选训练成本。
3. 分析 value 尺度对齐：至少记录/约束 online correction 相对 source/base correction 的
   范数；这比继续增加优化步数更直接。
4. 扩大或改变 replay 的代表性，再评价 replacement；当前 64 个 query-diverse/hard anchors
   会偏向困难局部样本。
5. 若仍坚持 unified/no-gate，应先解决 softmax 权重重分配；否则恢复 source/online 分开
   检索是更安全的对照。
