# TPA 在线知识更新与管理方案（V4.3：门控稳定性与旧版 K/V 替换 Oracle）

## 1. 目标与约束

本方案在现有 `CoBA_TF_Adapter` 基础上增加在线模式原型的提取、筛选、替换和持久化能力，同时遵守以下约束：

- 离线 source 原型与在线原型默认各 16 个，总容量 32。
- source 原型及其 query 网络在离线预训练结束后冻结，在线阶段不可删除、覆盖或更新。
- frequency adapter 按现有延迟标签 TTA 流程更新，不因固定时间或原型写入而重置 gate、参数或 Adam 状态。
- 只有完整预测区间标签到达后才提出候选原型，部分标签更新不会生成原型。
- 原型不是按固定时间无条件写入；V4.2 候选先进入 pending，必须在下一批
  样本与历史 anchors 上使 replay MSE 严格下降才会进入在线库。
- 新实现使用独立的 `TTA.METHOD=TPA`，原有 `COBA` 命令及 `scripts/coba_0408` 不变。

当前版本不实现扩容、原型合并或 EMA。在线 value 采用相对冻结 base/source 路径的稳定残差，不随 frequency adapter 或其他 online prototypes 的后续变化而重定义。

为长记忆实验增加三种互斥推理模式：

- `frequency_only`：只保留 online frequency adapter，用作“仅在线适配”基线；
- `source_only`：16 个 source prototypes + frequency adapter，不累计在线原型；
- `source_online`：16 个 source + 16 个 online prototypes + frequency adapter。

此外可通过 `REPLACEMENT_ENABLED=false` 在 online 区填满后冻结原型，用于单独检验“累计知识”与“持续替换”的作用。source 区在所有模式下都不会被在线样本覆盖。

## 2. 模块结构

### 2.1 双区原型库

每个变量拥有独立的 key/value：

- source 区：`[V, 16, D]` 的 key 与 `[V, 16, H]` 的 value；来自训练集离线预训练并永久保护。
- online 区：`[V, 16, D]` 的 key 与 `[V, 16, H]` 的 value；初始为空，只接受通过 replay 验证的候选。

推理时 source 与 online 分开检索，各自在自己的 codebook 内使用现有温度 `temperature=10.0` 计算 softmax。V4.1 不再无条件加入完整 online correction，而是使用固定 gate：

```text
Y_pred = Y_base
       + Delta_source
       + g_online * Delta_online_raw
       + Delta_frequency
```

分开检索避免新增 online key 改写 source 原型之间的 softmax 归一化关系。source 分支冻结；online 分支只保存 source 之外仍未解释的目标域残差。

### 2.2 固定余弦 × 范数 Gate

设 online 检索内部的 cosine 与 softmax 权重为 `c_j` 和 `w_j`。每个样本、每个变量分别计算：

```text
s_online = sum_j(w_j * c_j)
c_sim = ReLU(s_online)^2

Y_safe = Y_base + Delta_source
n_safe = RMS_h(Y_safe)
n_online = RMS_h(Delta_online_raw)
c_norm = n_safe / (n_safe + n_online + eps)

g_online = c_sim * c_norm
Delta_online = g_online * Delta_online_raw
```

该公式没有学习参数或可调阈值。余弦为负时 online 分支严格关闭；低正相似度经过平方后快速接近零。范数因子在 online correction 相对稳定 base/source 路径过大时自动衰减。`eps` 仅用于数值稳定。

Gate 只作用于 online prototype correction，不关闭 frequency adapter。推理、candidate admission 和 replacement replay 使用完全相同的公式；范数参考不包含持续变化的 frequency correction。

### 2.3 门控的简化解释与 `g=1` 消融

在线门控可以不把它理解为一个额外网络，而可以概括为两个安全因素的乘积：

`g_online = 相似度可靠性 × 修正幅值安全比例`

其中，`相似度可靠性 = ReLU(Softmax加权余弦相似度)^2`，`修正幅值安全比例`
为：

```
R_safe   = RMS_h(Y_base + Delta_source)
R_online = RMS_h(Delta_online_raw)
幅值比例 = R_safe / (R_safe + R_online + eps)
```

因此完整公式为：

\[
g_{t,v}=\left[\max\left(0,\sum_n\alpha_{t,v,n}s_{t,v,n}\right)\right]^2
\frac{R_{\mathrm{safe}}(t,v)}{R_{\mathrm{safe}}(t,v)+R_{\mathrm{online}}(t,v)+\epsilon}.
\]

最终输出使用 `g_online * Delta_online_raw`。它没有可学习参数，`eps` 只用于数值
稳定；当门控关闭时实现直接返回 `g_online=1`。当前持续 K/V 替换命令开启门控，
四个任务的总体平均门控系数约为 0.61--0.66，说明 online correction 通常会被
幅值比例和相似度共同衰减，而不是始终完整注入。

在相同 checkpoint、H=720、seed=0、分开检索和旧版完整 K/V 替换设置下，门控与
`g=1` 的结果如下。`g=1` 是关闭门控开关后的在线适配结果，不涉及重新训练
backbone 或生成新的 checkpoint。

| 模型 | 方向 | 当前门控 | `g=1` | `g=1` - 当前门控 |
|---|---|---:|---:|---:|
| PatchTST | H1→H2 | 0.685495 | 0.684727 | -0.000768 |
| PatchTST | H2→H1 | 0.638640 | 0.702632 | +0.063992 |
| DLinear | H1→H2 | 0.648295 | 0.657129 | +0.008833 |
| DLinear | H2→H1 | 0.611977 | 0.646695 | +0.034718 |
| **平均** |  | **0.646102** | **0.697356** | **+0.051254** |

上表平均列为四个方向的总体平均（PatchTST 与 DLinear 各自的平均值分别为
`0.662068→0.693679` 和 `0.630136→0.651912`）。除了 PatchTST H1→H2 外，
其余方向去掉门控均发生退化；DLinear H2→H1 的退化尤其明显。对应的理想检索
平均 MSE 也从 PatchTST `0.634904`、DLinear `0.604511` 变为 `0.658387`、
`0.614897`，说明门控不仅影响当前 query 的调用强度，也提高了候选 correction
在事后最优选择下的安全性。

逐方向的理想检索结果为：

| 模型 | 方向 | 当前门控 Oracle | `g=1` Oracle | `g=1` - 当前门控 |
|---|---|---:|---:|---:|
| PatchTST | H1→H2 | 0.654373 | 0.660918 | +0.006545 |
| PatchTST | H2→H1 | 0.615434 | 0.655856 | +0.040422 |
| DLinear | H1→H2 | 0.619171 | 0.624966 | +0.005795 |
| DLinear | H2→H1 | 0.589851 | 0.604828 | +0.014977 |

门控开启和关闭时 replacement 次数也会变化（按 H1→H2/H2→H1 排列，PatchTST：
门控 `48/57`、`g=1` 为 `52/76`；DLinear：门控 `58/109`、`g=1` 为 `21/48`），
因为门控同时参与 candidate replay loss、准入和
后续 frequency adapter 的 residual 学习。因此该消融是完整系统级对照；它不能
把“幅值比例”与“相似度平方”两个因素的因果贡献完全拆开，但已经证明直接令
`g=1` 并不安全。当前可将门控的主要作用概括为：在 query 不可靠或 online
correction 过大时，自动减少该分支对最终预测和后续适配轨迹的影响。

### 2.4 在线锚点池

锚点来自测试流中已经获得完整延迟标签的样本。每条记录保存：

- `sample_id`
- 归一化 query `q`
- 基础预测 `Y_base`
- 完整标签 `Y_gt`
- 当时冻结 source bank 对该样本的 correction `Delta_source`
- 基础模型误差 `MSE(Y_base, Y_gt)`

不保存原始长输入序列，也不保存 frequency correction。Replay 始终评价 `Y_base + Delta_source + Delta_online`，从而不依赖之后仍会变化的 frequency adapter 状态。

锚点池默认容量为 64。新锚点临时加入后，在展平的归一化 query 空间计算 L2/Frobenius 距离，找到全局最近的一对：

1. 删除基础模型误差较小、即更容易的样本；
2. 若误差相等，删除更旧的样本。

该机制不使用 novelty threshold，目标是在有限容量下保留困难且分散的在线模式。

## 3. 候选原型提取

候选只基于最新一个完整延迟标签批次。对样本 `i`：

```text
Delta_online_target_i = Y_gt_i - Y_base_i - Delta_source_i
```

候选不减去当前 `Delta_online`，也不减去 `Delta_frequency`。因为这两部分会持续改变，若把它们写进历史 value 的定义，旧 value 会随当前模型状态失去一致语义。`Y_base` 与冻结的 `Delta_source` 是稳定参照，因此已保存 value 在整个在线流中保持可解释。

value 始终保留完整预测区间，形状为 `[V, H]`；任何提取方式都只沿样本维聚合，不沿 horizon 维求平均。

因此，原型不会因为反复测试而逐步变成所有时间步相同的均值。当前版本也不对已接纳 value 做 EMA/merge，进一步避免累计“压平”。如果同一批样本本身的时间曲线接近常数，候选可以接近常数，但这是数据内容而不是维度处理造成的。

### 3.1 简单平均（`mean`）

```text
k_c = normalize(mean_i(q_i))
v_c[v, h] = mean_i(Delta_online_target_i[h, v])
```

该模式作为低复杂度、低方差的基线。

### 3.2 查询加权蒸馏（`query_weighted`）

先得到候选 key，再对每个变量分别计算样本权重：

```text
k_c = normalize(mean_i(q_i))
s_i,v = cosine(q_i,v, k_c,v)
w_i,v = softmax_i(tau * s_i,v)
v_c[v, h] = sum_i(w_i,v * Delta_online_target_i[h, v])
```

这里的 `tau` 复用当前检索温度 10.0，不增加新的超参数。它只控制样本权重的尖锐程度：

- `tau` 较大时，更偏向 query 与候选 key 最一致的样本；
- `tau` 较小时，更接近简单平均。

`tau` 不是 energy 指标，也不直接决定候选是否写入。

## 4. coherence 指标的含义

实现记录以下诊断量：

```text
distill_coherence = ||v_c||² / mean_i(||Delta_online_target_i||²)
```

它描述批次修正中有多少能量在聚合后仍然保持一致：

- 较高：样本修正方向更一致，平均后保留得更多；
- 较低：样本修正互相抵消，批次内部模式可能不一致。

该指标仅写入日志，不设阈值，不参与原型接纳或淘汰。这样可以先通过实验观察它与性能的关系，避免和 PKA 中的 energy threshold 混用。

## 5. 下一批验证、Replay 接纳与替换

V4.2 将候选生成与正式入库错开一个完整标签批次：

1. 批次 `t` 的完整标签到达后只生成 pending candidate，不立即写入；
2. 批次 `t+1` 的完整标签到达后，用“批次 `t+1` + 历史 anchors”评价该候选；
3. 历史 anchors 中属于候选生成批次 `t` 的样本按 `sample_id` 显式排除，
   防止同一批样本同时参与候选提取和准入评价；
4. 只有候选使整个 replay MSE 严格下降才提交；随后批次 `t+1` 再生成新的
   pending candidate；
5. 流中第一个批次只生成候选，不产生准入结果；流末最后一个尚未得到下一批
   验证的 pending candidate 不会入库。

Replay 集按 `sample_id` 去重。下一批样本全部保留，历史 anchors 仍由容量为 64
的多样性缓冲区提供。评价指标为所有 replay 元素上的 MSE：

```text
MSE(Y_base + Delta_source + gated_retrieve_online(query), Y_gt)
```

Replay 不加入 frequency correction；候选之间唯一变化的是 online bank。因此历史样本的评价不会被当前 frequency adapter 漂移污染。

`DELAYED_ADMISSION_ENABLED=false` 保留 V4.1 的同批生成/评价行为，作为兼容和
消融基线；默认配置仍为 `false`，只有新增 delayed 实验命令显式开启。该改动没有
引入 improvement threshold、recent/history 加权系数或其他新超参数。

### 5.1 在线槽位未满

比较：

- D：当前 online 原型库；
- D⁺：D + 候选原型。

仅当 `MSE(D⁺) < MSE(D)` 时写入候选，否则丢弃。

### 5.2 在线槽位已满

临时构造 `D + candidate`，对所有变量的 key cosine similarity 求平均，找到全局最相似的一对。只比较删除这对中的第一个或第二个原型：

1. 若候选与某个旧原型最相似，就是候选与该旧原型直接竞争；
2. 若两个旧原型最相似，删除其中一个可为候选释放槽位；
3. 删除候选等价于保留原始 D；
4. 只有某个替换方案的 replay MSE 严格低于原始 D，才提交替换。

该规则不引入相似度阈值、使用次数权重、驻留时间或多项加权系数。相似度只用于定位冗余竞争对，最终保留谁只由整个 replay buffer 的 MSE 决定。

source 原型不参与枚举，因此永远不会被在线候选淘汰。

## 6. Frequency adapter 的作用与重置策略

Frequency adapter 继续负责快速、连续地拟合当前局部频域偏移；online prototypes 负责保存经过 replay 验证、可长期复用的模式知识。两者时间尺度不同但同时存在。

本方案不重置 frequency adapter。模式尚未切换时按固定时刻重置会破坏已学到的局部适配，而且“候选被接纳”本身也不等于环境发生切换。

V4.2 中完整 delayed label 到达后的顺序为：先用当前批次验证上一批 pending
candidate，再用当前批次生成下一候选，最后使用原有学习率更新 frequency adapter。
若上一候选被接纳，frequency 分支会在包含新原型的输出上继续适配。这样不会把
旧 frequency 快照固化进 prototype value，也不需要为 adapter reset 引入模式切换阈值。

## 7. 配置、运行与输出

主要配置：

```yaml
TTA:
  METHOD: TPA
  EVAL_SPLITS: test  # 长流实验使用 train,val,test
  DUAL:
    CALI_NAME: TPAPrototypeAdapter
    CALI_INPUT_ENABLE: false
    CALI_OUTPUT_ENABLE: true
    COBA_ONLINE_ENABLED: true
  TPA:
    N_SOURCE: 16
    N_ONLINE: 16
    ANCHOR_CAPACITY: 64
    DISTILL_MODE: mean  # 或 query_weighted
    BANK_MODE: source_online  # frequency_only/source_only/source_online
    ONLINE_GATE_ENABLED: false  # gated 实验命令会设为 true
    DELAYED_ADMISSION_ENABLED: false  # delayed 变体显式设为 true
    SHADOW_FREQUENCY_DIAGNOSTIC: false  # 仅用于双 frequency 因果诊断
    UTILITY_ROUTING_ENABLED: false  # 冻结 q 的 delayed-label 1-NN/no-op 路由
    UTILITY_ROUTING_CAPACITY: 128  # 每个变量的 routing 地址资源上限
    REPLACEMENT_ENABLED: true
    REPLAY_BATCH_SIZE: 128
    SAVE_STATE: true
```

运行脚本：

- `scripts/tpa_0727/run_regular_tpa.sh`
- `scripts/tpa_0727/run_transfer_tpa.sh`
- `scripts/tpa_0727/run_eved_tpa.sh`
- `scripts/tpa_0727/run_etth_long_memory.sh`

长流脚本新增 `tpa_gated_delayed_no_replace` 与
`tpa_gated_delayed_replace` 两个下一批验证变体；`tpa_gated_no_replace` 与
`tpa_gated_replace` 保留 V4.1 同批准入，用于直接消融。旧
`tpa_no_replace`/`tpa_replace` 仍保持无 gate。

新增 `tpa_gated_delayed_utility_no_replace` 与
`tpa_gated_delayed_utility_shadow_no_replace`。它们固定使用 16 个 source 槽位、
16 个 online 槽位、mean residual、cosine²×norm gate、下一批验证和 no-replacement。
后者额外打开双 frequency shadow，用于分别报告路由直接作用和 frequency 轨迹作用。

`tpa_gated_delayed_shadow_no_replace` 在不改变主分支输出的前提下，额外维护一套
同初始化、同学习率、同 Adam 配置和同 partial/full-label 更新时序的 shadow
frequency adapter。shadow 只接收 `Y_base + Delta_source` 的误差，主 frequency
仍接收完整 source+online 输出的误差。每个真实预测时刻记录以下四个反事实：

```text
S0 = Y_base + Delta_source + Delta_frequency_shadow
S1 = S0 + Delta_online
M0 = Y_base + Delta_source + Delta_frequency_main
M1 = M0 + Delta_online
```

其中 `S1-S0` 隔离 online prototype 对独立 source-only frequency 轨迹的直接作用，
`M0-S0` 表示 online prototype 对 main frequency 学习轨迹的间接作用，`M1-S0`
是完整系统相对 shadow 的总作用。记录过程复刻 `ADJUST_PRED` 的前后预测拼接，
只读取 ground truth 计算日志，不用诊断结果更新任何参数。

shadow 诊断还对同一 `S0` 记录三种 online 检索：当前 softmax、query cosine 的
hard top-1，以及 label oracle。Oracle 对每个样本、变量分别枚举当前 online bank
中的单个 gated value，以完整 horizon MSE 选择最优槽位；`oracle_abstain` 额外允许
不使用 online correction。Oracle 只提供 value 库容量上界和路由伪标签，绝不参与
预测、准入或参数更新。

Utility routing 使用 delayed label 生成的 oracle action（online slot 或 -1=no-op）
作为非参数地址标签，保存每变量的 `(q, action)`。预测时对冻结 q 做 1-NN：命中
online slot 就读取该持久槽位的 residual value，命中 no-op 则输出零；没有地址或
槽位已被 replacement 删除时才回退原有 online softmax。它不训练新模块、不改变
query 投影器，也不引入相似度/收益阈值；capacity 只限制内存大小。label oracle
按稳定基线 `Y_base + Delta_source` 计算，避免把不断变化的 frequency correction
固化进长期 value 语义。

前三个脚本默认分别运行 `mean` 与 `query_weighted` 两种蒸馏方式；长流脚本默认使用 `mean`，可通过 `DISTILL_MODE=query_weighted` 切换。实验结束后，除原有 TTA 结果外，还会在 `RESULT_DIR` 保存：

- `*-prototype-updates.json`：每次候选的 coherence、接纳结果、前后 replay MSE、
  槽位和锚点统计；delayed 版本额外记录生成批次、验证批次和排除的 origin 数量；
- `*-prototype-state.pt`：source/online 原型、frequency adapter 参数、锚点池与更新历史；V4 状态带有 `stable_source_residual_v4` 语义标识。
- `*-split-metrics.json`：长流实验中 target train、val、test 三段各自的 MSE/MAE。
- `*-shadow-frequency-diagnostics.json`：forecast-time 四分支 MSE、逐 split 作用差值、
  有害样本比例、frequency 参数分歧及逐批摘要。

### 7.1 长流评估协议

`TTA.EVAL_SPLITS=train,val,test` 将目标数据集按原时间顺序拼成一条流。各 split 的预测目标窗口不重复；val/test 只保留构造首个输入窗口所需的历史上下文。每个预测仍必须等完整 horizon 标签到达后才能更新 adapter 或提出原型，因此没有使用未来标签预测当前样本。

这是 transductive delayed-label stream，而不是传统“只在 test split 上一次性评估”的协议。报告时必须同时给出三段指标，重点比较经过 train+val 长期积累后的 test 段，不能把三段总均值冒充标准 test 指标。

学习率含义也必须区分：

- `TTA.SOLVER.BASE_LR`：source prototype 与 query 网络的离线预训练学习率；
- `TTA.DUAL.COBA_ONLINE_LR`：online frequency adapter 学习率。

长流原型管理消融固定第二项为旧方法每个迁移方向的最佳值，只改变 bank mode、蒸馏方式和是否替换。

## 8. 代码落点与兼容性

- `tta/tpa_memory.py`：原型 adapter、锚点池、两种候选蒸馏和 replay 接纳逻辑。
- `tta/tpa_memory.py`：还包含固定容量 `UtilityRoutingMemory`、delayed oracle label
  生成、持久 slot 失效和 1-NN/no-op 路由。
- `tta/tpa.py`：复用 CoBA 数据流，只覆盖完整延迟标签更新与 TPA 状态保存。
- `config.py`：新增独立 `TTA.TPA` 配置节点。
- `main.py`：新增独立 `TPA` dispatch。
- `tta/coba.py`：仅在 adapter factory 注册新类型；旧类型的参数和执行分支不变。
- `tests/test_tpa_memory.py`：覆盖多样性锚点、两种蒸馏、稳定 source-relative value、
  低相似度关闭、范数限制、gated replay 一致性、最相似对替换，以及下一批接纳、
  origin 排除、负收益拒绝、utility 1-NN/no-op、slot 失效和 oracle label。

旧的 `TTA.METHOD=COBA` 和 `scripts/coba_0408` 不需要任何参数变化。
