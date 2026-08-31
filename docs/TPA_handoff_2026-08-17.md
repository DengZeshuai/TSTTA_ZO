# TSTTA / TPA 在线知识管理实验交接文档（2026-08-17）

本文档用于把当前代码状态、运行协议、实验结果、已确认结论和尚未实现的方案迁移到新的对话窗口。后续工作应先阅读本文，再根据需要查阅：

- `docs/TPA_online_knowledge_management.md`：当前 V4.2 机制设计与配置说明；
- `docs/TPA_experiment_analysis_2026-08-13.md`：从早期 V3 到 gate、delayed、shadow、oracle 的完整实验演进；
- `scripts/tpa_0727/run_etth_long_memory.sh`：当前 ETTh1/ETTh2 长流实验入口；
- `scripts/tpa_0727/analyze_tpa_results.py`：实验结果汇总工具。

## 1. 当前目标与约束

研究目标是在 TSTTA/CoBA-TF 基础上增加在线知识更新与管理，使模型能够：

1. 保留 source 域离线学习到的知识；
2. 在目标域 delayed labels 到达后累计可长期复用的新模式；
3. 优于仅使用 online frequency adapter；
4. 尽量优于“离线 source prototype + online frequency adapter”；
5. 降低 source 域最优 prototype 学习率迁移到目标域后的负作用；
6. 不依靠大量需要跨数据集重新调整的阈值和加权系数。

工程约束：

- source/online prototype 默认各 16 个；
- source query、source keys 和 source values 在离线预训练后冻结；
- online frequency adapter 继续使用旧方法在各迁移方向上的最佳学习率；
- 不按固定时间重置 frequency adapter；
- 只有完整预测区间标签到达后才能提出或验证 online prototype；
- 新功能使用独立 `TTA.METHOD=TPA`；
- `scripts/coba_0408` 中旧命令不做修改；
- 所有新增安全机制默认关闭，旧配置不显式启用时保持原行为。

## 2. 仓库与工作区快照

- 仓库路径：`/linyuanping/dzs/codes/TSTTA`
- 推荐环境：conda 环境 `tstta`
- 当前日期：2026-08-17
- 当前工作树尚未提交，不要使用 `git reset --hard` 或覆盖现有改动。

当前 `git status --short`：

```text
 M .gitignore
 M config.py
 M datasets/loader.py
 M docs/TPA_online_knowledge_management.md
 M tests/test_tpa_memory.py
 M tta/coba.py
 M tta/tpa.py
 M tta/tpa_memory.py
?? docs/TPA_experiment_analysis_2026-08-13.md
?? docs/TPA_handoff_2026-08-17.md
?? scripts/tpa_0727/analyze_tpa_results.py
?? scripts/tpa_0727/run_etth_long_memory.sh
```

`.gitignore` 中已有改动可能包含用户原有修改，后续不要无关覆盖。实验结果均保存在本地 `results/` 下，迁移机器或清理目录前应单独复制。

## 3. TPA 当前结构

### 3.1 输出组成

当前正式预测为：

\[
Y_{\text{final}} = Y_{\text{base}}
+ \Delta_{\text{source}}
+ \Delta_{\text{online}}
+ \Delta_{\text{frequency}}.
\]

各分支含义：

- `Y_base`：冻结 forecasting backbone 的基础预测；
- `Delta_source`：离线训练的 source prototype bank 检索输出；
- `Delta_online`：目标流中 delayed-label 验证后加入的 online prototype 输出；
- `Delta_frequency`：持续在线梯度更新的 frequency adapter 输出。

Source 和 online bank 分开 softmax 检索，不再把 32 个 key 拼接后进行一次联合 softmax。

### 3.2 Source bank

Source bank 参数形状为：

```text
static_keys:   [V, N_source, D]
static_values: [V, N_source, H]
```

`query_net`、`static_keys` 和 `static_values` 在 source 离线预训练期间联合学习；进入目标流后全部冻结。离线 value 是完整 horizon 的时域修正基，但当前 query 可以改变多个 source values 的混合权重，因此 source 分支可能在训练域中隐式学习不同相位的组合。

### 3.3 Online bank

Online bank 为固定容量 buffer：

```text
online_keys:       [V, N_online, D]
online_values:     [V, N_online, H]
online_valid:      [N_online]
online_sample_ids: [N_online]
```

当前稳定 value 定义为：

\[
v_{\text{online}} = Y_{gt} - Y_{base} - \Delta_{source}.
\]

这使历史 value 不依赖随后不断变化的 frequency adapter 或其他 online prototypes。它表示冻结 base/source 路径尚未解释的目标域残差。

候选支持两种蒸馏：

- `mean`：沿候选批次样本维直接平均，当前默认；
- `query_weighted`：按 query 与候选平均 key 的相似度进行 softmax 加权，仅作为消融。

`distill_coherence`/energy ratio 当前只写日志，不参与接纳，不增加阈值。

### 3.4 固定 online gate

现有 softmax 即使所有 online keys 都不匹配，也必须让权重和为 1。V4.1 增加无训练参数、无显式阈值的 gate：

```text
s_online = sum_j softmax(tau * cosine_j) * cosine_j
c_sim = ReLU(s_online)^2

Y_safe = Y_base + Delta_source
c_norm = RMS(Y_safe) / (RMS(Y_safe) + RMS(Delta_online_raw) + eps)

g_online = c_sim * c_norm
Delta_online = g_online * Delta_online_raw
```

该公式在正式 inference、candidate replay 和 replacement replay 中一致使用。低余弦相似度时 correction 接近零；范数项限制 online correction 相对安全预测的幅值。

### 3.5 Anchors 与候选接纳

`DiverseOnlineAnchorBuffer` 默认容量为 64。buffer 满后寻找最相似的一对 anchor，保留其中 base MSE 更高、信息更困难的一项，因此尽量减少重复，同时不依据最近使用次数删除。

V4.2 delayed admission：

1. 批次 `t` 的完整标签到达后只生成 pending candidate；
2. 批次 `t+1` 到达后，用完整下一批和历史 anchors 验证；
3. 历史 anchors 中属于 candidate 生成批次的样本按 ID 排除；
4. 只有候选 bank 的 replay MSE 严格低于当前 bank 才正式写入；
5. 然后使用批次 `t+1` 产生新的 pending candidate。

没有设置 improvement margin、novelty threshold 或 recent/history 权重。

### 3.6 满库后的两种策略

- `REPLACEMENT_ENABLED=False`：前 16 个通过验证的 online slots 填满后冻结；
- `REPLACEMENT_ENABLED=True`：把 candidate 临时加入，找到 cosine 最相似的一对，只比较删除这两者中哪一个能使完整 replay MSE 最低。

现有实验显示持续 replacement 不稳定，因此当前诊断默认使用 no-replacement。

### 3.7 Frequency adapter

Frequency adapter 对当前 `concat(history, Y_base)` 做 FFT、逐频率复数仿射变换和 iFFT。它天然更容易随当前输入相位变化。

当前从不按固定时刻或 prototype 入库事件重置 frequency adapter，因为“新增原型”不等于模式已经切换。完整标签到达后的顺序是：验证上一 pending、生成下一 pending、再按旧流程更新 frequency adapter。

## 4. 已实现诊断

### 4.1 双 frequency adapter shadow

`SHADOW_FREQUENCY_DIAGNOSTIC=True` 时复制一套同初始化、同学习率、同 Adam 和同 partial/full-label 更新时序的 shadow frequency adapter：

```text
shadow 训练目标：Y_base + Delta_source + Delta_frequency_shadow
main   训练目标：Y_base + Delta_source + Delta_online + Delta_frequency_main
```

每个真实预测时刻记录：

```text
S0 = source + shadow frequency
S1 = source + shadow frequency + online prototype
M0 = source + main frequency
M1 = source + main frequency + online prototype
```

用途：

- `S1-S0`：online prototype 在独立 source-only frequency 轨迹上的直接作用；
- `M0-S0`：online prototype 改变 frequency 学习轨迹的间接作用；
- `M1-S0`：完整系统总作用。

Shadow 只记录反事实，不改变 main 分支状态。已验证最终 shadow 状态与独立 source-only 完全一致，main 状态与未启用 shadow 的 TPA 完全一致。

### 4.2 Softmax / hard / label oracle

在同一 source-only shadow 和同一 online bank 上记录：

- 当前 softmax 检索；
- query cosine hard top-1；
- `oracle forced`：完整标签下枚举单个 online slot，选择 MSE 最低项；
- `oracle abstain`：额外允许选择零 correction。

Oracle 按样本、变量分别枚举，使用同一个单原型 cosine²×norm gate。它只用于上界诊断和产生潜在伪标签，不参与正式预测、参数更新或候选接纳。

## 5. 代码落点

| 文件 | 当前作用 |
|---|---|
| `main.py` | 已有独立 `TTA.METHOD == "TPA"` dispatch |
| `config.py` | `TTA.EVAL_SPLITS` 和 `TTA.TPA.*` 默认配置 |
| `datasets/loader.py` | 按时间顺序拼接 target train→val→test，split 内窗口不混合 |
| `tta/coba.py` | 注册 `TPAPrototypeAdapter`，支持长流 split metrics |
| `tta/tpa_memory.py` | 双 bank、固定 gate、anchors、蒸馏、delayed admission、replacement、状态持久化 |
| `tta/tpa.py` | TPA 适配流程、冻结 source、frequency 更新、shadow/oracle 诊断、结果保存 |
| `tests/test_tpa_memory.py` | 当前 15 个单元测试 |
| `scripts/tpa_0727/run_etth_long_memory.sh` | ETTh1↔ETTh2 H=720 长流主实验 |
| `scripts/tpa_0727/analyze_tpa_results.py` | 扫描结果目录并生成 `analysis_summary.csv` |

兼容性说明：

- `scripts/coba_0408` 没有被修改；
- `TTA.EVAL_SPLITS` 默认仍为 `test`；
- gate、delayed admission 和 shadow 默认均为 `False`；
- 已测试的 ETTh frequency-only/source-only 长流基线恢复并匹配旧数值；
- 尚未重新执行 `scripts/coba_0408` 的全部命令矩阵，因此后续若准备提交代码，仍建议补一组旧命令 smoke test。

## 6. 关键配置与学习率含义

默认配置位于 `config.py`：

```yaml
TTA:
  EVAL_SPLITS: test
  TPA:
    N_SOURCE: 16
    N_ONLINE: 16
    ANCHOR_CAPACITY: 64
    DISTILL_MODE: mean
    REPLAY_BATCH_SIZE: 128
    COHERENCE_EPS: 1e-8
    SAVE_STATE: true
    BANK_MODE: source_online
    REPLACEMENT_ENABLED: true
    ONLINE_GATE_ENABLED: false
    DELAYED_ADMISSION_ENABLED: false
    SHADOW_FREQUENCY_DIAGNOSTIC: false
```

两个容易混淆的学习率：

- `TTA.SOLVER.BASE_LR`：source prototype/query 离线预训练学习率；
- `TTA.DUAL.COBA_ONLINE_LR`：目标流中的 online frequency adapter 学习率。

ETTh1↔ETTh2 H=720 长流脚本固定为：

| 方向 | source/offline LR | online frequency LR |
|---|---:|---:|
| ETTh1→ETTh2 | 0.05 | 0.01 |
| ETTh2→ETTh1 | 0.01 | 0.03 |

本轮方法消融没有重新调整 online frequency LR，性能差异来自 bank 管理而不是降低适配强度。

## 7. 运行方法

### 7.1 长流协议

`TTA.EVAL_SPLITS=train,val,test` 把目标域三个 split 按原始时间顺序拼成一条 delayed-label 流：

```text
target train -> target val -> target test
```

ETTh 长流样本数：

```text
train: 9637
val:   2765
test:  2765
```

每个当前预测仍只使用当时可获得的输入；完整 horizon label 到达后才更新 adapter 或 memory。该协议用于研究长期记忆，不应把 train+val+test 总均值冒充标准 test 指标。正式比较优先读取 `*-split-metrics.json` 的独立 `test` 段。

### 7.2 推荐复现命令

进入仓库：

```bash
cd /linyuanping/dzs/codes/TSTTA
```

基线：

```bash
RESULT_ROOT=./results/tpa_recheck GPU_ID=0 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 frequency_only

RESULT_ROOT=./results/tpa_recheck GPU_ID=1 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 source_only
```

当前核心诊断变体：

```bash
RESULT_ROOT=./results/tpa_recheck GPU_ID=0 \
  bash scripts/tpa_0727/run_etth_long_memory.sh \
  ETTh1 ETTh2 tpa_gated_delayed_shadow_no_replace

RESULT_ROOT=./results/tpa_recheck GPU_ID=1 \
  bash scripts/tpa_0727/run_etth_long_memory.sh \
  ETTh2 ETTh1 tpa_gated_delayed_shadow_no_replace
```

其它可选变体：

```text
coba32
tpa_no_replace
tpa_replace
tpa_gated_no_replace
tpa_gated_replace
tpa_gated_delayed_no_replace
tpa_gated_delayed_replace
tpa_gated_delayed_shadow_no_replace
```

默认蒸馏为 `mean`。运行 query-weighted 消融：

```bash
DISTILL_MODE=query_weighted RESULT_ROOT=./results/tpa_query_recheck GPU_ID=0 \
  bash scripts/tpa_0727/run_etth_long_memory.sh \
  ETTh1 ETTh2 tpa_gated_delayed_no_replace
```

汇总一个结果根目录：

```bash
conda run --no-capture-output -n tstta \
  python scripts/tpa_0727/analyze_tpa_results.py \
  results/tpa_recheck
```

输出默认写入 `results/tpa_recheck/analysis_summary.csv`。

### 7.3 其它 TPA 脚本

```text
scripts/tpa_0727/run_regular_tpa.sh
scripts/tpa_0727/run_transfer_tpa.sh
scripts/tpa_0727/run_eved_tpa.sh
```

这些脚本是早期 TPA 网格入口，默认参数并不等同于当前 H=720 长流诊断协议。继续当前研究时优先使用 `run_etth_long_memory.sh`。

### 7.4 结果文件

每次 TPA 运行通常保存：

- `config.yaml`：实际配置；
- `*_results.csv`：主程序聚合结果；
- `*-split-metrics.json`：train/val/test 独立指标；
- `*-prototype-updates.json`：候选、replay gain、接纳/拒绝、slot；
- `*-prototype-state.pt`：adapter、online bank、anchors 和 memory 状态；
- `*-shadow-frequency-diagnostics.json`：S0/S1/M0/M1、hard/oracle 和逐 split 归因。

## 8. 实验结果总览

除早期 eVED/ETTm1→ETTm2 实验外，以下 ETTh 长流结果均为 PatchTST、H=720、seed 0。它们用于机制诊断，尚不能视为多 seed 统计结论。

### 8.1 早期 V3：学习率敏感性

结果：`results/tpa_analysis_0813/analysis_summary.csv`。

- eVED vehicle 10→455：TPA-mean、source LR `1e-3` 三 seed MSE `0.503931±0.001329`，比 No TTA `0.533425` 改善 5.53%；该方向不需要降到 `1e-5`。
- ETTm1→ETTm2：TPA-mean、source LR `1e-3` 三 seed MSE `0.162855±0.000195`，仍比 No TTA `0.162389` 差 0.287%；`1e-5` 为 `0.162052±0.000027`。
- 相比旧 CoBA-TF，TPA 把 ETTm 高/低 source LR 性能差距从约 0.785% 降到 0.496%，敏感度降低约 36.8%，但没有消除负迁移。
- query-weighted 没有显示稳定优势；eVED 中 MSE 与 MAE 方向还不一致。

### 8.2 V3 ETTh 长记忆

结果：`results/tpa_long_memory_0813/analysis_summary.csv`。

| 方法 | H1→H2 test MSE | H2→H1 test MSE |
|---|---:|---:|
| frequency adapter only | 0.371201 | 0.726823 |
| 16 source + frequency | 0.370062 | **0.708887** |
| 旧 CoBA：32 source + frequency | 0.379926 | 0.712618 |
| V3 mean/no-replacement | **0.368280** | 0.716745 |
| V3 query/no-replacement | 0.371496 | 0.716338 |
| V3 mean/replacement | 0.430812 | 0.774815 |
| V3 query/replacement | 0.390109 | 0.753516 |

长期累计在两个方向都优于 frequency-only，但只在 H1→H2 同时超过 source-only。持续替换显著有害。

### 8.3 V4 稳定残差：重要失败结果

正式结果：`results/tpa_stable_residual_0814/analysis_summary.csv`。

`results/tpa_stable_residual_invalid_train_mode_0814` 是一次遗漏恢复 eval mode 的无效实验，不能用于结论。

| 方法 | H1→H2 test MSE | H2→H1 test MSE |
|---|---:|---:|
| source-only | **0.370062** | **0.708887** |
| V4 mean/no-replacement | 0.633417 | 0.776979 |
| V4 query/no-replacement | 0.649445 | 0.781600 |
| V4 mean/replacement | 0.504549 | 0.833174 |
| V4 query/replacement | 0.471957 | 0.835463 |

V4 崩溃原因不是 stable residual 本身，而是 source/online 分开检索后 online softmax 权重恒和为 1，无法在不匹配时输出零 correction。Online correction RMS 远高于 source correction。

### 8.4 V4.1 固定 gate

结果：`results/tpa_similarity_norm_gate_0815/analysis_summary.csv`。

| 方法 | H1→H2 test MSE | H2→H1 test MSE |
|---|---:|---:|
| source-only | **0.370062** | 0.708887 |
| gated/no-replacement | 0.420968 | **0.667091** |
| gated/replacement | 0.436890 | 0.691396 |

Gate 相比 ungated V4 大幅恢复性能，证明“可拒绝 online correction”和幅值控制是必要机制。但方向不对称：H2→H1 获益，H1→H2 仍明显负迁移。

### 8.5 V4.2 delayed admission

结果：`results/tpa_delayed_admission_0815/analysis_summary.csv`。

| 方向/方法 | train | val | test |
|---|---:|---:|---:|
| H1→H2 source-only | 0.821374 | 0.475354 | **0.370062** |
| H1→H2 immediate/no-replace | 0.833893 | 0.656747 | 0.420968 |
| H1→H2 delayed/no-replace | 0.829836 | 0.637958 | 0.418114 |
| H1→H2 delayed/replacement | 0.845716 | 0.525632 | 0.408761 |
| H2→H1 source-only | **0.656824** | 0.528867 | 0.708887 |
| H2→H1 immediate/no-replace | 0.694065 | 0.490036 | **0.667091** |
| H2→H1 delayed/no-replace | 0.695787 | **0.488727** | 0.667150 |
| H2→H1 delayed/replacement | 0.678072 | 0.512758 | 0.710357 |

Delayed validation 在 H1→H2 拒绝了 3 个只对生成批次有效的早期候选，但只带来小幅改善；H2→H1 最终保留槽位与 immediate 版本相同。结论：同批过拟合不是 H1→H2 负迁移的主要原因，持续 replacement 仍不稳定。

### 8.6 双 frequency shadow 精确归因

结果目录：`results/tpa_shadow_frequency_forecast_0817/`。

| 方向/split | S0 | S1 | M0 | M1 |
|---|---:|---:|---:|---:|
| H1→H2 train | **0.821374** | 0.825880 | 0.841339 | 0.829836 |
| H1→H2 val | **0.475354** | 0.764251 | 0.467441 | 0.637958 |
| H1→H2 test | **0.370062** | 0.441012 | 0.425241 | 0.418114 |
| H2→H1 train | **0.656824** | 0.700976 | 0.670482 | 0.695787 |
| H2→H1 val | 0.528867 | 0.508902 | 0.534552 | **0.488727** |
| H2→H1 test | 0.708887 | 0.671899 | 0.700633 | **0.667150** |

H1→H2 test：

- online 直接作用 `S1-S0 = +0.070949`，MSE 增加 19.17%；
- frequency 轨迹作用 `M0-S0 = +0.055178`，MSE 增加 14.91%；
- 完整系统 `M1-S0 = +0.048052`，MSE 增加 12.98%；
- val/test 分别有 95.05%/75.48% 样本被 online correction 直接伤害。

H2→H1 test：

- online 直接作用 `S1-S0 = -0.036988`；
- frequency 轨迹作用 `M0-S0 = -0.008254`；
- 完整系统 `M1-S0 = -0.041737`，相对 S0 改善 5.89%。

结论：H1→H2 的首要问题是 online prototype 的直接输出/路由，frequency 被带偏是第二问题。同一个 main adapter 上简单开关 online 会被其补偿关系误导，因此需要 shadow。

### 8.7 Softmax、hard top-1 与 oracle

结果目录：`results/tpa_retrieval_oracle_0817/`。详细 oracle 字段位于各方向的 `*-shadow-frequency-diagnostics.json`。

| 方向/split | S0 | softmax | hard top-1 | oracle forced | oracle abstain |
|---|---:|---:|---:|---:|---:|
| H1→H2 train | 0.821374 | 0.825880 | 0.846152 | 0.731912 | **0.726747** |
| H1→H2 val | 0.475354 | 0.764251 | 0.769461 | 0.456158 | **0.456110** |
| H1→H2 test | 0.370062 | 0.441012 | 0.452632 | 0.310273 | **0.310085** |
| H2→H1 train | 0.656824 | 0.700976 | 0.711847 | 0.603276 | **0.589771** |
| H2→H1 val | 0.528867 | 0.508902 | 0.513113 | 0.468920 | **0.468720** |
| H2→H1 test | 0.708887 | 0.671899 | 0.665148 | 0.606423 | **0.606243** |

路由统计：

| 方向/split | softmax 等效原型数 | query top-1 与 oracle 一致率 | oracle 使用 online 的变量比例 |
|---|---:|---:|---:|
| H1→H2 val | 8.19 | 19.10% | 21.38% |
| H1→H2 test | 8.17 | 20.43% | 25.85% |
| H2→H1 val | 12.47 | 14.31% | 48.40% |
| H2→H1 test | 12.54 | 20.60% | 51.17% |

16 槽位随机一致率为 6.25%。Hard top-1 在 H1→H2 比 softmax 更差，说明多 value 平均不是首要问题；同一 value bank 在 oracle 下显著优于 source-only，说明库中存在有用 value，主要瓶颈是当前 target query/key 不能正确路由到 useful value/no-op。

### 8.8 表示诊断

No-replacement 最终状态：

- H1→H2 online key 平均 pair cosine 约 0.865，中心化有效秩 1.70/15；
- H1→H2 online value 有效秩约 2.67/15；
- H1→H2 target anchor 逐变量 query 有效秩约 1.06，而 source key 有效秩约 14.91；
- H1→H2 online value 的时间差分/RMS 约 0.065，真实 target residual 约 0.206，value 有过度平滑迹象；
- H2→H1 online key 平均 pair cosine 约 0.900、有效秩约 1.72；online value 有效秩约 3.78。

Replacement 能增加 key 几何多样性，却没有稳定提高未来 test，说明正交、去重或 novelty 只能保证表示不同，不能保证 value 对累计样本或未来分布有效。

## 9. 当前已经确认的结论

1. Source bank 不是当前 H1→H2 崩溃的主要来源；测试过的 source-only 略优于 frequency-only。
2. Stable source-relative residual 是合理的长期 value 语义，但分离检索后必须允许 online 分支近似输出零。
3. 固定 cosine²×norm gate 有效防止全幅度崩溃，但无法判断“相似 key 对应的 value 是否真的有用”。
4. 下一批 delayed admission 能减少同批过拟合，但不能保证跨 split 长期复现。
5. 持续 replacement 容易在有限 anchors 上产生 slot churn，两个方向不稳定，不应作为默认。
6. mean 蒸馏比 query-weighted 更适合作为当前默认，后者没有稳定优势。
7. H1→H2 的主要问题是 target query→online useful value/no-op 的路由错误；frequency 轨迹偏移是次要但独立的问题。
8. Online values 并非整体无效，因为 label oracle 在两个方向都给出很大的潜在改善。
9. 当前结果仍是单 seed、单 backbone、H=720 的机制筛选，不能宣称统计显著或普适 non-negative transfer。

## 10. 已实现的效用路由与后续方向

本节记录 utility routing 的实现状态，以及尚未验证的 phase/query 校准方向。

### 10.1 不训练额外模块的效用 routing memory（已实现）

当前实现是在 delayed label 到达后，对每个样本、变量枚举：

\[
\ell_0 = \operatorname{MSE}(Y_{\text{no-online}},Y),
\quad
\ell_j = \operatorname{MSE}(Y_{\text{no-online}}+\Delta_j,Y),
\]

得到 `oracle-best slot`（包含 slot -1=no-op），保存 `(q, a*)` 作为非参数效用检索地址，不训练新 router，也不更新 query 投影器。预测时按变量使用冻结 q 的 1-NN 地址，从已有 online value 中取对应槽位；命中 no-op 时输出严格为零，路由无可用地址时回退原有 online softmax。当前正式命令使用固定容量 128、延迟一批入库、禁止 replacement。

实现中每变量维护固定总容量 128，超容量时优先删除同一 label 下最相似的地址，否则删除最旧地址；槽位 replacement 时同步失效旧槽位地址。容量是资源预算，不是相似度判定阈值。

该方案只能解决“已有 value 选错”；如果不同 oracle labels 对应几乎相同的 q，则任何只依赖 q 的检索都无法解决。实验显示它确实降低了路由错误，但尚未在两个迁移方向都超过所有旧方案，详见第 10.5 节。

### 10.2 Query 统计校准

不更新 query network，仅在距离计算前使用 running mean/variance：

\[
\tilde q = \operatorname{normalize}
\left(\frac{q-\mu_q}{\sqrt{\sigma_q^2+\epsilon}}\right).
\]

目的是削弱 target query 的公共主方向，放大被冻结投影中仍存在的弱区分信息。尚未实现，应在原始 q、中心化 q、标准化 q 间做严格消融。

### 10.3 Value 相位问题与 oracle phase 诊断

一个输入窗口在当前实现中每个变量产生一个 q，而不是对未来 720 个点产生 720 个 q。但滑窗持续移动时，同一周期模式的不同相位可能产生大量 query；更重要的是，online value 是长度 720 的固定时域残差，可能绑定入库时相位。

Source values 同样是长度 720 的时域基，因此理论上也存在相位限制；区别是 source query/key/value 在大量 source 滑窗上联合训练，可以通过多个 value 混合隐式吸收一部分相位变化。Online value 是直接蒸馏的残差快照，风险更大。Frequency adapter 使用当前输入 FFT，天然更接近相位等变。

建议先做两个仅使用标签的上界诊断：

1. source correction 原始结果 vs source correction 允许 oracle circular shift；
2. online oracle-best slot vs oracle-best slot + oracle-best phase shift。

若只有 online phase oracle 显著改善，保持 source bank 不变，并给每个 online value 保存来源时的：

\[
Y_{safe}=Y_{base}+\Delta_{source}
\]

作为相位参考。未来用当前/来源 `Y_safe` 的去均值、RMS 归一化互相关估计因果相移，再移动 online value。该方案不训练新网络。

更彻底但改动更大的方向是保存相对于当前安全预测的复数频率响应：

\[
G_j = \frac{E_j\overline{S_j}}{|S_j|^2+\epsilon},
\quad
S_j=FFT(Y_{safe,j}),
\quad
E_j=FFT(Y_j-Y_{safe,j}),
\]

未来由 `IFFT(G_j * FFT(Y_safe,t))` 重构 correction。此方案尚未验证，不应直接替换 source bank。

### 10.4 若未来允许训练额外 router

此前讨论过用 delayed oracle-best slot 监督一个独立、轻量的 target router：冻结 source query/bank、online values、frequency 和 gate，只训练含 no-op 类的线性 head。该方案也尚未实现。当前用户倾向先探索不额外训练模块的方法，因此优先级低于 utility 1-NN 和 phase 诊断。

### 10.5 效用路由实验（2026-08-20）

运行命令：

```bash
PATH=/linyuanping/miniconda3/bin:$PATH \
RESULT_ROOT=./results/tpa_utility_routing_0820 GPU_ID=0 \
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 \
  tpa_gated_delayed_utility_shadow_no_replace

PATH=/linyuanping/miniconda3/bin:$PATH \
RESULT_ROOT=./results/tpa_utility_routing_0820 GPU_ID=1 \
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh2 ETTh1 \
  tpa_gated_delayed_utility_shadow_no_replace
```

`stream_test_mse` 是按 train→val→test 顺序连续测试后，test split 的全量平均；`shadow_without_online_mse` 是同一频率适配器的关闭 online counterfactual，`main_with_online_mse` 是实际主分支。

| 方向 | source-only / shadow S0 | 旧 gated+delayed | 新 utility route | utility route 与 oracle action 一致率 | 使用 online 槽位比例 |
|---|---:|---:|---:|---:|---:|
| ETTh1→ETTh2 test | 0.3701 | 0.4181 | **0.3771** | 72.89% | 16.60% |
| ETTh2→ETTh1 test | 0.7089 | 0.6671 | **0.6736** | 59.00% | 52.90% |

分段结果（新方案）：

| 方向 | train MSE | val MSE | test MSE |
|---|---:|---:|---:|
| ETTh1→ETTh2 | 0.8353 | 0.4707 | 0.3771 |
| ETTh2→ETTh1 | 0.6912 | 0.5156 | 0.6736 |

结论：冻结 q 的 utility 1-NN 明显提高了路由质量。ETTh1→ETTh2 的 test 增量由旧方案相对 source-only 的 +0.0481 降至 +0.0071，说明此前的检索错误基本被抑制；但还没有稳定做到 non-negative transfer。ETTh2→ETTh1 中新方案仍比 source-only 好 -0.0353，但比旧 gated+delayed 的 0.6671 高 +0.0065。因而“主要问题是 query→action 路由错误”得到支持，但还存在方向相关的 value 相位/频率交互和 no-op 校准问题。

需要注意：utility route 的 oracle label 使用稳定的 `Y_base + Δ_source`，刻意不把可变 frequency correction 写入长期 value 语义；因此上述结果验证的是路由错误是否能在稳定 residual 框架下缓解，不是 phase alignment 的最终结果。当前仍是单 seed、H=720、16+16 槽位实验。

## 11. 推荐继续实验顺序

不要同时引入 routing cache、query whitening、phase alignment 和新的 replacement 规则。建议按以下顺序隔离问题：

1. **Oracle phase 上界诊断**：在现有 shadow/oracle 结果上增加 `slot + shift` 枚举，判断固定时域 value 是否是主要瓶颈。
2. **Frozen-q 可预测性诊断**：使用历史 delayed oracle labels，离线评估原始/中心化/标准化 q 的 leave-one-batch-out 1-NN slot/no-op 准确率；当前 utility route 的在线命中率已提供初步证据，但还不是严格的离线消融。
3. 在 utility routing 已实现的基础上，先做 capacity、no-op 比例和多 seed 消融，避免引入新的阈值或可训练 router。
4. 若 phase oracle 贡献更大：先实现 source-relative causal phase alignment，再评估 utility routing。
5. 只有 frozen q 无法预测 oracle label 时，才考虑引入非学习频谱/自相关特征，或最后再训练独立 target router。
6. 机制在 H1→H2 和 H2→H1 都不低于 source-only 后，再扩展其它 horizon、ETTm1↔ETTm2 和更多 backbone。

每一步都必须继续报告：

- `frequency-only`；
- `source-only`；
- `source + current online mechanism`；
- train/val/test 分段 MSE；
- shadow S0/S1/M0/M1；
- routing 与 oracle gap。

## 12. 当前测试状态

2026-08-20 在 conda 环境 `tstta` 中重新执行：

```bash
conda run --no-capture-output -n tstta \
  python -m unittest tests.test_tpa_memory
```

结果：

```text
Ran 19 tests in 0.058s
OK
```

同时通过：

```bash
conda run --no-capture-output -n tstta python -m py_compile \
  config.py datasets/loader.py tta/coba.py tta/tpa.py tta/tpa_memory.py \
  scripts/tpa_0727/analyze_tpa_results.py

bash -n scripts/tpa_0727/run_etth_long_memory.sh \
  scripts/tpa_0727/run_regular_tpa.sh \
  scripts/tpa_0727/run_transfer_tpa.sh \
  scripts/tpa_0727/run_eved_tpa.sh
```

单元测试覆盖：mean/query 蒸馏、stable residual、低相似度 gate 关闭、范数限制、gated replay 一致性、frequency-only、满库冻结、closest-pair replacement、delayed 下一批验证、负收益拒绝、utility 1-NN/no-op/槽位失效、oracle label、旧 state 字段兼容、target channel 选择以及 train→val→test 顺序。

## 13. 新对话窗口可直接使用的上下文

可以把下面内容复制给新的 Codex 对话：

```text
请继续 /linyuanping/dzs/codes/TSTTA 中的 TPA 在线知识管理研究。
先完整阅读 docs/TPA_handoff_2026-08-17.md，必要时再阅读
docs/TPA_online_knowledge_management.md 和
docs/TPA_experiment_analysis_2026-08-13.md。

当前代码已经实现 V4 stable source-relative residual、source/online 分离检索、
固定 cosine²×norm gate、下一批 delayed admission、closest-pair replacement、
冻结 q 的 utility 1-NN/no-op routing、双 frequency shadow 和 softmax/hard/oracle 诊断。所有新开关默认关闭，
scripts/coba_0408 未修改。当前工作树未提交，请保留已有改动。

当前最重要结论：H1→H2 的主要问题是 target query 无法把样本路由到 useful
online value/no-op，而不是 values 整体无用；同一 value bank 的 oracle-abstain
test MSE 为 0.310085，显著优于 source-only 0.370062，但当前 softmax 为
0.441012。H2→H1 oracle-abstain 为 0.606243，source-only 为 0.708887。
delayed admission 只小幅影响结果，replacement 不稳定。

下一步是增加 oracle slot + oracle phase shift 上界诊断，并评估冻结 q 的原始/中心化/标准化
1-NN 对 oracle-best slot/no-op 的严格离线可预测性。utility routing cache 已实现，
但 phase alignment 和额外 router 仍未实现。任何进一步实现都应
最小修改、默认关闭，并在 scripts/tpa_0727 增加独立命令。
```
