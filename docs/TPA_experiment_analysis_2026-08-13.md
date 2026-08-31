# TPA 在线知识管理实验分析（2026-08-13）

## 1. 结论摘要

当前 TPA V3 **能够缓解但不能完全解决** source prototype 在跨数据集迁移中的负面影响和学习率敏感性。

- 在 eVED 车辆 10→455 的跨域实验中，TPA 使用 source prototype 学习率 `1e-3` 时效果良好，不需要降到 `1e-5`；三 seed 平均 MSE 比无 TTA 降低 5.53%。
- 在真正的 ETTm1→ETTm2 跨数据集实验中，`1e-3` 仍产生负迁移：三 seed 平均 MSE 比无 TTA 高 0.287%；使用 `1e-5` 才比无 TTA 低 0.208%。
- 相比原 CoBA-TF，TPA 在 ETT 跨数据集、`1e-3` 下将 MSE 从 0.163352 降到 0.162855，并将 `1e-3` 与 `1e-5` 的性能差距从 0.785% 降到 0.496%，即学习率敏感度降低约 36.8%。
- 但是 TPA 的 replay 判据只保证候选优于“当前原型库”，不保证整条适配路径优于 base model；frequency adapter 更新也不受该安全判据保护。因此当前机制没有端到端的 non-negative transfer 保证。
- 当前 replay objective 是 MSE。eVED 上 MSE 明显改善，但 MAE 反而变差，说明不能用单一 MSE 结论概括全部性能。
- 新增 ETTh1↔ETTh2 全目标流实验后，冻结首批 16 个 online prototypes 在两个方向都优于 online-adapter-only，但只在 ETTh1→ETTh2 同时超过 source-only；持续替换则在两方向都显著退化。

因此，目前最准确的判断是：

> TPA V3 已经降低了 source knowledge 的跨域伤害和学习率敏感性，但尚未达到“不再需要跨域调整 source prototype 学习率”的目标。

## 2. 实验设置

### 2.1 eVED 跨车辆域

- Backbone：PatchTSTPCD
- 源域/目标域：vehicle 10 → vehicle 455
- 预测长度：24
- 已训练预测模型：`checkpoints/0729_full_gpu_pcd/PatchTSTPCD/eVED_24_1e-4_ep_30_10_to_455`
- source/online prototypes：16/16
- online anchor capacity：64
- frequency adapter 学习率：固定为 `1e-3`
- source prototype 学习率：`1e-3` 与 `1e-5`
- 蒸馏：主要比较 `mean`；`query_weighted` 做 seed 0 对照
- 随机种子：0、1、2

### 2.2 ETTm1→ETTm2 跨数据集

- Backbone：DLinear
- 源域/目标域：ETTm1 → ETTm2
- 预测长度：96
- 预测模型：在 ETTm1 上训练 30 epochs，训练学习率 `1e-4`
- 检查点：`checkpoints/tpa_analysis_0813/DLinear/ETTm1_96`
- 原 CoBA-TF：32 个 source prototypes
- TPA：16 个 source prototypes + 16 个 online prototypes
- online anchor capacity：64
- frequency adapter 学习率：固定为 `1e-3`
- source prototype 学习率：`1e-3` 与 `1e-5`
- 随机种子：0、1、2

所有 TPA 候选只使用已经到达的完整 delayed labels。结果汇总文件位于：

`results/tpa_analysis_0813/analysis_summary.csv`

## 3. eVED 结果

### 3.1 目标域 vehicle 455

| 方法 | source LR | MSE | MAE | 相对无 TTA 的 MSE |
|---|---:|---:|---:|---:|
| No TTA | — | 0.533425 | 0.453099 | — |
| TPA-mean，3 seeds | `1e-3` | 0.503931 ± 0.001329 | 0.467288 ± 0.001958 | -5.53% |
| TPA-mean，3 seeds | `1e-5` | 0.518853 ± 0.001380 | 0.477869 ± 0.001259 | -2.73% |
| TPA-query，seed 0 | `1e-3` | 0.503056 | 0.466570 | -5.69% |

在该迁移方向上，`1e-3` 不仅没有产生有害更新，而且比 `1e-5` 的 MSE 低 2.88%。这说明在线原型管理在某些域迁移中确实允许保留较大的 source learning rate。

但 MAE 给出相反信号：TPA-mean 的 `1e-3` 和 `1e-5` 分别使 MAE 比无 TTA 高 3.13% 和 5.47%。原因是原型接纳与 frequency adapter 都以 MSE 为优化目标，对少量大误差的改善可能伴随更多小误差上升。

### 3.2 vehicle 10 源域测试（seed 0）

| 方法 | source LR | MSE | MAE |
|---|---:|---:|---:|
| No TTA | — | 0.615714 | 0.496178 |
| TPA-mean | `1e-3` | 0.585055 | 0.530740 |
| TPA-mean | `1e-5` | 0.596157 | 0.535464 |

源域与目标域的 MSE 都偏好 `1e-3`，但 MAE 都变差。因此 eVED 结果支持“降低 MSE 学习率敏感性”，不支持“所有指标全面提升”。

## 4. ETTm1→ETTm2 结果

### 4.1 跨数据集目标域，三 seed

| 方法 | source LR | MSE | MAE | 相对无 TTA 的 MSE |
|---|---:|---:|---:|---:|
| No TTA | — | 0.162389 | 0.259913 | — |
| CoBA-TF | `1e-3` | 0.163352 ± 0.000086 | 0.261824 ± 0.000148 | +0.593% |
| CoBA-TF | `1e-5` | 0.162080 ± 0.000001 | 0.259652 ± 0.000001 | -0.190% |
| TPA-mean | `1e-3` | 0.162855 ± 0.000195 | 0.261233 ± 0.000277 | +0.287% |
| TPA-mean | `1e-5` | 0.162052 ± 0.000027 | 0.259607 ± 0.000058 | -0.208% |
| TPA-query，seed 0 | `1e-3` | 0.163117 | 0.261477 | +0.448% |

TPA 相对原 CoBA-TF 的改善：

- `1e-3`：MSE 降低约 0.304%；
- `1e-5`：MSE 降低约 0.018%；
- 高/低 source LR 的性能差距由 0.785% 降到 0.496%，敏感度降低约 36.8%。

但是三个 seed 中 `1e-3` 的 TPA 都差于 `1e-5`，且平均结果仍差于无 TTA。这表明在线知识管理只缓解了 source-domain 超参数的副作用，没有消除它。

### 4.2 ETTm1 源域测试（seed 0）

| 方法 | source LR | MSE | MAE |
|---|---:|---:|---:|
| No TTA | — | 0.371472 | 0.393665 |
| CoBA-TF | `1e-3` | 0.359728 | 0.385505 |
| CoBA-TF | `1e-5` | 0.367922 | 0.390783 |
| TPA-mean | `1e-3` | 0.362353 | 0.386804 |
| TPA-mean | `1e-5` | 0.367158 | 0.389833 |

源域明显偏好 `1e-3`，而 ETTm2 目标域偏好 `1e-5`。这复现了待解决的问题：源域最优的 prototype learning rate 迁移后并不安全。

## 5. 在线管理机制行为分析

### 5.1 Replay 接纳逻辑确实在工作

每次被接纳的候选都满足保存日志中的：

`best_replay_mse < baseline_replay_mse`

eVED seed 0 的 TPA-mean 共提出 1007 个候选，接纳 373 个，接纳率 37.0%。最终 online bank 达到 16 个槽位后继续通过 expansion-deletion 替换。

### 5.2 大量替换只有数值级收益

ETTm1→ETTm2 三 seed 中：

- `1e-3` 平均接纳率为 70.2%；
- `1e-5` 平均接纳率为 56.7%；
- `1e-3` 下 93.4% 的已接纳候选，其 replay MSE 改善小于 `1e-4`；
- `1e-5` 下该比例为 92.1%。

因此严格的“小于”判据虽然逻辑正确，但会接受大量收益很小的替换，形成 online slot churn。它们对当前 replay set 有微小改善，不代表对下一个未见窗口有改善。

### 5.3 Source prototype 不是唯一问题

在 ETT 最终 64 个 diverse anchors 上，联合 source+online bank 的 MSE 通常略优于 online-only bank：

- `1e-3`：联合 bank 相对 online-only 平均改善约 0.99%；
- `1e-5`：联合 bank 相对 online-only 平均改善约 0.03%。

因此 ETT 的整体负迁移不能简单归结为“最终 source bank 一直有害”。更可能的原因是：

1. source bank 在在线过程早期或非 anchor 样本上的作用不同；
2. source correction 会改变 frequency adapter 的梯度轨迹；
3. replay buffer 偏向多样且困难样本，与完整测试分布的平均 MSE 不完全一致；
4. 每次候选仅相对当前 D 进行比较，没有相对 base model 进行安全比较。

eVED seed 0 中也观察到一个反例：最终 anchors 上 combined MSE 为 1.9879，online-only 为 1.9726，source bank 使该子集变差约 0.78%。当前联合 softmax 没有机制在这种情况下关闭 source bank。

### 5.4 `query_weighted` 暂未显示稳定优势

- eVED seed 0：query-weighted 与 mean 基本相同，MSE 仅改善约 0.00026；
- ETT seed 0：query-weighted 比 mean 更差，且差于无 TTA。

当前不能认定查询加权蒸馏优于简单平均。`tau=10` 会使权重较尖锐，在 recent batch 模式不纯时可能放大少数样本。

## 6. 为什么当前方案不能保证 non-negative transfer

当前 replay competition 的比较对象是：

`当前 bank D` 与 `D + candidate / D 替换一个 online prototype`。

它没有比较：

- base prediction；
- frequency-only prediction；
- source-only prediction；
- online-only prediction。

因此它只能回答“新候选是否改善当前 bank”，不能回答“当前 bank 是否值得使用”。此外，frequency adapter 每次梯度更新都会保留，不经过 replay 接纳；即使 prototype manager 很安全，frequency path 仍可能造成负迁移。

另一个问题是候选 value 使用 `Y_final - Y_base`，其中包含 source retrieval correction。若 source correction 在目标域有偏，候选可能把该偏差再次蒸馏进 online slots。Replay 可以拒绝明显有害候选，但难以识别只对当前 replay 轻微有利、对未来窗口有害的候选。

## 7. 推荐的下一版改进顺序

### 7.1 第一优先级：加入 base-safe controller

在 delayed replay 上同时评估：

1. `Y_base`；
2. `Y_base + frequency_delta`；
3. `Y_base + source_delta + frequency_delta`；
4. `Y_base + source_delta + online_delta + frequency_delta`。

只有 full path 优于安全基线时才启用原型修正；否则回退到 frequency-only 或 base prediction。这样原型接纳不再只是 D 与 D⁺ 的内部竞争。

### 7.2 第二优先级：source/online 分离检索与动态 gate

不要把 source 与 online keys 直接拼接后做一次联合 softmax，改成：

```text
Y = Y_base
  + alpha_src * Delta_src
  + alpha_on  * Delta_online
  + Delta_freq
```

`alpha_src` 与 `alpha_on` 根据已经到达的 replay labels 更新或离散选择。目标域发现 source harmful 时，`alpha_src` 可以降到 0，而不删除 source knowledge；回到源域时仍可恢复。

### 7.3 第三优先级：frequency adapter 条件接受，而非定时重置

在一次 delayed-label 梯度更新前保存 adapter 快照，比较更新前后的 replay loss：

- 改善则保留；
- 变差则回滚该次更新。

这不是固定时间重置，不会在模式未切换时丢失有效知识；它只拒绝已经由 delayed labels 证明有害的更新。

### 7.4 第四优先级：减少微小收益替换

优先采用不增加连续阈值的双集合规则：

- recent loss 必须下降；
- online-anchor loss 不得上升；
- 两者同时满足才写入。

这比仅比较两者的加权总 MSE 更难通过对某一小部分 replay 过拟合。如果仍然频繁替换，再增加相对改善 margin 或最短驻留时间。

### 7.5 候选 value 消融

建议比较：

1. 当前的 `Y_final - Y_base`；
2. 监督修正 `Y_gt - Y_base`；
3. 去除 source correction 后的 adapter/online residual。

其中第 2 种充分利用已到达的 delayed label，可避免把 source bias 蒸馏回 online bank。

## 8. 当前可支持与不可支持的论文结论

可以支持：

- diverse anchors + expansion-deletion 能降低原 CoBA 的目标域误差；
- TPA 降低了 source prototype 学习率敏感性；
- online bank 能保存对目标域 replay 有效的新模式。

暂时不能支持：

- TPA 已消除 negative transfer；
- source-domain 最优学习率可直接迁移到任意目标域；
- query-weighted 蒸馏稳定优于简单平均；
- MSE 改善意味着 MAE 同时改善。

下一轮应先实现 base-safe controller、分离 source/online gate 和 frequency update rollback，再在至少四个 ETT 迁移方向、四个预测长度和多个 backbone 上验证。

## 9. ETTh1↔ETTh2 长记忆实验补充

### 9.1 问题与协议

本轮专门回答三个问题：

1. 在固定旧方法最优 online adapter 学习率后，在线原型累计是否优于仅在线适配；
2. 是否优于离线原型库 + online adapter；
3. online bank 填满后，继续替换是否更有效。

设置如下：

- backbone：PatchTST，预测长度 720；
- source 模型：分别在 ETTh1/ETTh2 上训练 30 epochs，训练学习率 `1e-4`；
- 流：目标域 train → val → test，按时间顺序，完整 delayed label 到达后才更新；
- 每段窗口数：train 9637、val 2765、test 2765；
- ETTh1→ETTh2：source prototype LR 固定 0.05，online adapter LR 固定 0.01；
- ETTh2→ETTh1：source prototype LR 固定 0.01，online adapter LR 固定 0.03；
- TPA 容量：16 source + 16 online；旧 CoBA 使用 32 source prototypes；
- seed：0。该轮用于机制诊断，尚不是多 seed 最终统计。

这里的 source prototype LR 是 `TTA.SOLVER.BASE_LR`；online frequency adapter LR 是 `TTA.DUAL.COBA_ONLINE_LR`。本轮固定后者，不在方法之间重新调参。

完整结果在 `results/tpa_long_memory_0813/analysis_summary.csv`，复现命令在 `scripts/tpa_0727/run_etth_long_memory.sh`。

### 9.2 经长期积累后的目标 test 段

| 方法 | ETTh1→ETTh2 MSE | ETTh2→ETTh1 MSE |
|---|---:|---:|
| online adapter only | 0.371201 | 0.726823 |
| 16 source + online adapter | 0.370062 | **0.708887** |
| 旧 CoBA：32 source + online adapter | 0.379926 | 0.712618 |
| 16 source + 16 online，mean，不替换 | **0.368280** | 0.716745 |
| 16 source + 16 online，query-weighted，不替换 | 0.371496 | 0.716338 |
| 16 source + 16 online，mean，持续替换 | 0.430812 | 0.774815 |
| 16 source + 16 online，query-weighted，持续替换 | 0.390109 | 0.753516 |

ETTh1→ETTh2 支持在线累计优势：mean/no-replacement 相对 online-only、source-only 和旧 CoBA32 分别改善 0.787%、0.482% 和 3.066%。

ETTh2→ETTh1 只得到部分支持：mean/no-replacement 相对 online-only 改善 1.387%，但相对 source-only 退化 1.109%，相对旧 CoBA32 退化 0.579%。因此“在线原型累计稳定优于两个基线”目前不能成立。

### 9.3 train/val/test 分段现象

ETTh1→ETTh2 的 mean/no-replacement MSE 为：

- train：0.825157；
- val：0.452433；
- test：0.368280。

它在 train 段不优于 online-only（0.822216），但在 val/test 后期转为更好。这符合长期记忆需要积累后才体现价值的假设。

ETTh2→ETTh1 的 mean/no-replacement MSE 为：

- train：0.657268；
- val：0.529447；
- test：0.716745。

它在最终 test 段优于 online-only，但没有超过 source-only。方向不对称说明 online bank 保存的早期目标训练模式不一定覆盖后续 test 模式。

### 9.4 为什么持续替换明显有害

不替换版本在两个方向都只接纳 16 次，全部发生在目标 train 段；bank 填满后保持稳定。

持续替换版本的行为是：

| 方向/蒸馏 | train 接纳 | val 接纳 | test 接纳 | 总接纳/提案 |
|---|---:|---:|---:|---:|
| h1→h2 mean | 155 | 62 | 36 | 253/344 |
| h1→h2 query | 135 | 64 | 37 | 236/344 |
| h2→h1 mean | 166 | 65 | 45 | 276/460 |
| h2→h1 query | 150 | 66 | 43 | 259/460 |

mean replacement 相对不替换使最终 test MSE 分别恶化 16.98% 和 8.10%。原因不是“没有新模式可写入”，而是 replay 上的严格微小下降造成高频 slot churn：

- replay buffer 只有 64 个困难/多样锚点，不代表完整未来分布；
- 判据没有最小改善 margin，数值级收益也会触发替换；
- candidate value 蒸馏自当前 `Y_final-Y_base`，会携带当前 source、online 和 frequency correction；
- 每次换槽会改变联合 softmax 的全部权重，局部 replay 改善可累积成未来分布退化。

因此当前证据明确反对“bank 满后无条件继续使用现有 replacement 判据”。更安全的默认选择是先冻结 bank。

### 9.5 mean 与 query-weighted

不替换时，query-weighted：

- h1→h2 从 0.368280 退化到 0.371496；
- h2→h1 从 0.716745 小幅改善到 0.716338，但仍不及 source-only。

它没有显示稳定优势。查询温度 10 会偏向与平均 key 最相似的少数样本，可能降低候选对长时间分布的代表性。当前应把 mean 作为默认，而把 query-weighted 保留为消融。

### 9.6 本轮可下的结论

可以支持：

- 完整目标 train+val 的 delayed-label 流能揭示只用短 test 流看不到的长期记忆收益；
- online prototypes 在两个方向都优于 online-adapter-only，其中 h1→h2 还同时超过 source-only 与旧 CoBA32；
- 固定原有最佳 online adapter LR 后，性能差异确实来自知识库管理，而非重新调 online LR；
- 当前持续替换机制明显不安全，冻结首批经过 replay 验证的 16 个 online prototypes 更稳。

不能支持：

- 在线累计已经稳定超过 source-only；
- 持续替换比不替换有效；
- query-weighted 稳定优于简单平均；
- 单 seed、单 horizon 的结果足以证明普适性。

下一步应优先把 replacement 判据改成“recent 必须改善 + long-term anchors 不退化 + 最小相对改善 margin + 原型最短驻留时间”，再只重跑 replacement 组。若 h2→h1 仍不能超过 source-only，再引入 source/online 独立 gate，而不是继续调整 online adapter 学习率。

## 10. V4 稳定残差与最相似对替换实验（2026-08-14）

### 10.1 实现与有效性检查

V4 按进一步收敛后的方案做了四项改变：

1. online value 固定为 `Y_gt - Y_base - Delta_source`，不再保存会随时间变化的 frequency/online correction；
2. source 与 online 分开 softmax 检索，输出采用加法 `Y_base + Delta_source + Delta_online + Delta_frequency`；
3. prototype replay 固定评价 `Y_base + Delta_source + Delta_online`，完全排除 frequency adapter；
4. 满库后只找到 `D + candidate` 中 cosine 最相似的一对，再用整个 replay buffer 的 MSE 决定删除两者中的哪一个；不增加相似度阈值、margin、使用次数或加权系数。

Online frequency adapter LR 仍固定为 H1→H2 的 0.01 和 H2→H1 的 0.03；source prototype LR 仍为 0.05 和 0.01。数据流、seed、backbone、horizon 和上一轮完全相同。

流程重排初版曾遗漏 frequency optimizer 之后恢复 eval mode。该问题会使 TPA 的 frequency-only 基线偏离旧结果，因此对应目录已标记为 `results/tpa_stable_residual_invalid_train_mode_0814`，不参与任何结论。修复后 H1→H2 frequency-only 总流 MSE 精确恢复为旧值 0.67476046，10 个单元测试全部通过。以下正式结果位于 `results/tpa_stable_residual_0814/analysis_summary.csv`。

### 10.2 最终目标 test 段结果

| 方法 | H1→H2 MSE | H2→H1 MSE |
|---|---:|---:|
| online frequency adapter only | 0.371201 | 0.726823 |
| 16 source + frequency adapter | **0.370062** | **0.708887** |
| 旧 CoBA：32 source + frequency adapter | 0.379926 | 0.712618 |
| V3：16 source + 16 online，mean，不替换 | 0.368280 | 0.716745 |
| V4 stable residual，mean，不替换 | 0.633417 | 0.776979 |
| V4 stable residual，query，不替换 | 0.649445 | 0.781600 |
| V4 stable residual，mean，最相似对替换 | 0.504549 | 0.833174 |
| V4 stable residual，query，最相似对替换 | 0.471957 | 0.835463 |

V4 没有解决负迁移，反而明显退化。其最佳变体在 H1→H2 是 query/replacement，仍比 source-only 差 27.53%；H2→H1 的最佳变体是 mean/no-replacement，仍比 source-only 差 9.61%。因此不能继续把“稳定残差 + 分离检索后直接相加”作为默认方法。

当前两条迁移流中，source-only 相对 frequency-only 分别改善约 0.31% 和 2.47%。在固定旧 online LR 的前提下，现阶段主要负作用来自 online correction，而不是 source bank；这不等价于 source 在所有跨数据集任务上都安全。

### 10.3 最相似对替换做到了去重，但去重不等于有效

| 方向/方式 | train/val/test 接纳数 | 最终 online key 平均 pair cosine | anchor source-only MSE | anchor source+online MSE |
|---|---:|---:|---:|---:|
| H1→H2 mean，不替换 | 16/0/0 | 0.857 | 2.490 | 2.645 |
| H1→H2 mean，替换 | 220/62/35 | 0.387 | 2.490 | 2.166 |
| H1→H2 query，替换 | 217/69/35 | 0.405 | 2.490 | 2.179 |
| H2→H1 mean，不替换 | 16/0/0 | 0.900 | 1.316 | 1.480 |
| H2→H1 mean，替换 | 259/97/74 | 0.455 | 1.316 | 1.026 |
| H2→H1 query，替换 | 262/97/74 | 0.455 | 1.316 | 1.026 |

替换确实把平均 key cosine 从约 0.86/0.90 降到 0.39/0.46，说明“在最相似对中竞争”有效减少了重复模式。但 H2→H1 的 test MSE 同时从不替换的 0.777 恶化到 0.833。这直接支持前面的判断：正交、去重或新颖性只能说明表示不同，不能证明该模式对累计样本或未来分布有效。

替换版还表现出 92% 以上的接纳率。严格 `<` 虽然没有显式阈值，但任何数值级 replay 改善都可触发换槽，因此高频 churn 仍然存在。closest-pair 将每次替换的试验数从 16 降到 2，却没有天然解决长期过拟合。

### 10.4 失败的核心原因：online 分支没有“拒绝检索”能力

分离检索后，online softmax 权重对 online slots 的和恒为 1。即使当前 query 与所有 online keys 都不匹配，模型也必须输出某个 online value 的加权平均，不能选择 `Delta_online=0`。最终 anchors 上 online correction RMS 约为 0.52～0.64，而 source correction RMS 只有 0.08～0.13；online 分支已成为持续生效的主要修正路径。

这解释了两个现象：

1. 不替换版本保存的前 16 个训练期模式高度相似，却被强制应用到后续 val/test 的所有样本；
2. 替换版本在 64 个困难/多样 anchors 上显著降低 replay MSE，但这些 anchors 不是完整未来分布，因而出现“anchor 更好、真实 test 更差”。

V3 的联合 softmax 虽然 value 语义不够稳定，却允许 source keys 与 online keys 竞争，间接抑制了不匹配 online prototypes 的权重。V4 去掉这种竞争后，稳定 value 的优点被无条件 online correction 的副作用完全覆盖。

### 10.5 Query-weighted 仍无稳定优势

Query-weighted 在 H1→H2 replacement 中优于 mean（0.472 对 0.505），但在 H2→H1 中略差（0.835 对 0.833），两种不替换实验也都差于 mean。结论与 V3 一致：它可以作为消融，但不能作为默认蒸馏方式。`distill_coherence` 继续只作为日志指标，实验没有根据它增加接纳阈值。

### 10.6 下一步最小改动建议

保留已经验证正确的两部分：稳定 value `Y_gt-Y_base-Delta_source` 与 closest-pair replay replacement。下一步只修复 online 分支的无条件激活：

```text
g_online(q) = softmax(
    tau * max_similarity_source(q),
    tau * max_similarity_online(q)
)[online]

Y = Y_base + Delta_source + g_online(q) * Delta_online + Delta_frequency
```

该 gate 复用现有 cosine 和 `tau=10`，不增加阈值或可调加权系数；source/online 仍分开检索，online 只有在相对 source 更匹配时才获得较大权重。它比单纯对 key/value 做正交约束更直接地处理本轮已证实的问题。

在实现该 gate 前，不建议继续调 source prototype LR 或 online adapter LR，也不建议增加更多 novelty/energy/usage 阈值。下一轮应先只重跑四个 mean 组（frequency-only、source-only、gated no-replacement、gated closest-pair replacement）；若 H1→H2/H2→H1 都恢复到 source-only 附近，再扩展 query-weighted 和更多迁移方向。

## 11. V4.1 固定余弦 × 范数 Gate 实验（2026-08-15）

### 11.1 实现

实际实现采用比 10.6 节建议更直接的绝对相似度安全 gate。对每个样本、变量分别计算：

```text
s_online = sum_j(softmax(tau * cosine_j) * cosine_j)
c_sim = ReLU(s_online)^2

Y_safe = Y_base + Delta_source
c_norm = RMS_h(Y_safe) / (
    RMS_h(Y_safe) + RMS_h(Delta_online_raw) + eps
)

g_online = c_sim * c_norm
```

输出为 `Y_safe + g_online*Delta_online_raw + Delta_frequency`。该 gate 没有学习参数和可调阈值，并在 inference、admission replay、replacement replay 中保持一致。旧命令默认关闭 gate；新增命令为 `tpa_gated_no_replace` 和 `tpa_gated_replace`。

实验继续使用 mean distillation、16 source + 16 online、64 anchors、PatchTST/H720、seed 0 和完整 target train→val→test 流。online adapter LR 保持 H1→H2 的 0.01、H2→H1 的 0.03。正式结果位于 `results/tpa_similarity_norm_gate_0815/analysis_summary.csv`。

### 11.2 最终 test 结果

| 方法 | H1→H2 MSE | H2→H1 MSE |
|---|---:|---:|
| frequency-only | 0.371201 | 0.726823 |
| 16 source + frequency adapter | **0.370062** | 0.708887 |
| ungated V4，mean，不替换 | 0.633417 | 0.776979 |
| gated V4.1，mean，不替换 | 0.420968 | **0.667091** |
| ungated V4，mean，closest-pair replacement | 0.504549 | 0.833174 |
| gated V4.1，mean，closest-pair replacement | 0.436890 | 0.691396 |

Gate 对四种方向/替换组合都显著优于 ungated V4：H1→H2 不替换改善 33.54%，H2→H1 不替换改善 14.14%，两个 replacement 组分别改善 13.41% 和 17.02%。因此它成功解决了 V4 的全幅度 online correction 崩溃。

但“加入 online gate 后稳定优于训练集原型”只能得到方向相关的部分支持：

- H2→H1：gated/no-replacement 相对 source-only 改善 5.90%，gated/replacement 改善 2.47%；在线累计有明确优势。
- H1→H2：gated/no-replacement 仍比 source-only 差 13.76%，gated/replacement 差 18.06%；尚未消除负迁移。

### 11.3 分段结果

| 方向/方法 | train | val | test |
|---|---:|---:|---:|
| H1→H2 source-only | 0.821374 | 0.475354 | 0.370062 |
| H1→H2 gated/no-replacement | 0.833893 | 0.656747 | 0.420968 |
| H1→H2 gated/replacement | 0.853350 | 0.526898 | 0.436890 |
| H2→H1 source-only | 0.656824 | 0.528867 | 0.708887 |
| H2→H1 gated/no-replacement | 0.694065 | 0.490036 | 0.667091 |
| H2→H1 gated/replacement | 0.678910 | 0.518457 | 0.691396 |

H2→H1 的在线记忆收益主要出现在经过长期累计后的 val/test，符合长期记忆假设。H1→H2 的主要问题集中在 val：前 16 个训练早期原型在目标分布切换后仍产生错误 correction。

### 11.4 Gate 实际作用尺度

| 方向/方法 | 平均 gate | raw online RMS | gated online RMS | 最终 anchor source→source+online MSE |
|---|---:|---:|---:|---:|
| H1→H2 不替换 | 0.450 | 0.611 | 0.241 | 2.490→2.380 |
| H1→H2 replacement | 0.500 | 0.702 | 0.287 | 2.490→2.146 |
| H2→H1 不替换 | 0.312 | 0.622 | 0.169 | 1.316→1.297 |
| H2→H1 replacement | 0.508 | 0.647 | 0.314 | 1.316→0.992 |

Gate 将无 gate 时约 0.61～0.70 RMS 的 correction 压到 0.17～0.31，验证了范数安全项按预期工作。H1→H2 replacement 的最终 anchors 明显改善但 test 仍退化，再次说明当前 anchors 与未来完整分布存在偏差。

Replacement 仍不是默认选择：H1→H2 接纳 314/344 次，H2→H1 接纳 374/460 次。替换后的 anchor query 与 online keys 加权相似度约 0.98，导致平均 gate 回升到约 0.50；这反映 replacement 在有限 replay 上共同适配并提高匹配度，却不保证未来 test 泛化。不替换版本在两个方向都更好。

### 11.5 当前结论

固定 gate 是必要且有效的安全机制，应保留；mean/no-replacement 是当前 gated 版本中更稳的默认设置。但现有单 seed 结果只能支持 H2→H1 超过 source-only，不能宣称双向稳定优于训练集原型。

下一步不应立刻增加相似度阈值。更关键的问题是 H1→H2 的前 16 个原型全部来自训练流早期、key 平均 cosine 仍高达 0.857。应优先研究“不替换但延迟形成/覆盖更长时间范围的 16 个槽位”，或让 admission 的历史部分与 recent batch 分开验证，避免首批局部模式永久占满 bank。

## 12. V4.2 下一批 + 历史 Anchors 延迟准入（2026-08-15）

### 12.1 实现与协议

V4.1 在同一个完整标签批次上提取候选并评价候选，存在生成集与验证集重合。
V4.2 增加 `DELAYED_ADMISSION_ENABLED`：批次 `t` 只生成 pending candidate，
批次 `t+1` 到达后才用“完整下一批 + 历史 anchors”做反事实 replay。历史 anchors
中所有属于生成批次 `t` 的样本均按 ID 排除。只有新库 MSE 严格小于旧库才提交，
没有增加阈值或 recent/history 权重。

实验设置保持 mean、16 source + 16 online、固定 cosine×norm gate、64 anchors、
完整 target train→val→test 流和 seed 0。online frequency adapter LR 仍为 H1→H2
的 0.01、H2→H1 的 0.03；没有重新调学习率。结果位于
`results/tpa_delayed_admission_0815/analysis_summary.csv`。

### 12.2 分段 MSE

| 方向/方法 | train | val | test |
|---|---:|---:|---:|
| H1→H2 source-only | 0.821374 | 0.475354 | **0.370062** |
| H1→H2 V4.1 gated/no-replacement | 0.833893 | 0.656747 | 0.420968 |
| H1→H2 V4.2 delayed/no-replacement | **0.829836** | 0.637958 | 0.418114 |
| H1→H2 V4.1 gated/replacement | 0.853350 | 0.526898 | 0.436890 |
| H1→H2 V4.2 delayed/replacement | 0.845716 | 0.525632 | 0.408761 |
| H2→H1 source-only | **0.656824** | 0.528867 | 0.708887 |
| H2→H1 V4.1 gated/no-replacement | 0.694065 | 0.490036 | **0.667091** |
| H2→H1 V4.2 delayed/no-replacement | 0.695787 | **0.488727** | 0.667150 |
| H2→H1 V4.1 gated/replacement | 0.678910 | 0.518457 | **0.691396** |
| H2→H1 V4.2 delayed/replacement | **0.678072** | **0.512758** | 0.710357 |

这里的 test 是 `*-split-metrics.json` 中独立 test 段；主程序最后打印的 `MSE mean`
是 train+val+test 整条流的聚合值，不能代替该列。

### 12.3 准入行为与效果判断

不替换版本中，H1→H2 的 V4.1 保存
`[96,193,218,243,268,293,342,439,464,489,514,527,540,553,566,579]`；
V4.2 在下一批上拒绝 218、243、553，并用后续 604、629、654 补足 16 个槽位。
这证明延迟验证不是形式变化，确实滤掉了三个只在生成批次上看起来有效的候选。
对应 test MSE 改善 0.68%，val 改善 2.86%。

H2→H1 两个不替换版本最终保留的 16 个 candidate ID 完全相同，因此 test 几乎
不变（0.667091→0.667150）。这说明该方向早期候选本身具备相邻批次稳定性，延迟
验证没有额外收益，也没有造成实质破坏。

持续替换的结论仍不稳定：延迟验证使 H1→H2 test 改善 6.44%，却使 H2→H1
test 恶化 2.74%。其根因是“下一批 + 64 anchors 上的即时 replay gain”仍只是
有限历史上的局部目标；replacement 可持续改变全部 16 个在线槽位，许多很小的
局部 gain 会累积成对未来 test 不利的库。延迟一批降低了同批过拟合，却不能证明
候选具有跨季节、跨 split 的长期价值。

### 12.4 当前结论

- V4.2 delayed/no-replacement 是更稳的默认实验变体：H1→H2 小幅改善，H2→H1
  基本持平，并且不需要新阈值。
- 它仍未解决 H1→H2 相对 source-only 的负迁移：0.418114 比 0.370062 高 12.98%。
- H2→H1 delayed/no-replacement 仍比 source-only 低 5.89%，保持在线长期记忆收益。
- delayed/replacement 不应设为默认；当前一正一负，说明持续替换仍需要比单步
  replay gain 更可靠的长期评价，而不是继续增加手工阈值。
- 以上均为单 seed 结果，只能作为机制筛选，不能作为统计显著性结论。

## 13. 双 Frequency Adapter Shadow 归因实验（2026-08-17）

### 13.1 严格反事实协议

主 frequency adapter 与 shadow frequency adapter 从完全相同的参数开始，使用相同
的学习率、Adam、partial-label 和 full-label 更新时序。区别只有训练目标：

```text
shadow: Y_base + Delta_source + Delta_frequency_shadow
main:   Y_base + Delta_source + Delta_online + Delta_frequency_main
```

在每个真实预测时刻、任何当前批次标签参与知识库之前，计算四个输出：

```text
S0 = source + shadow frequency
S1 = source + shadow frequency + online prototype
M0 = source + main frequency
M1 = source + main frequency + online prototype
```

四分支使用与正式评估相同的 `ADJUST_PRED` 拼接。结果通过两个逐元素一致性检查：

- `S0` 的 train/val/test 与独立 source-only 实验完全一致；
- `M1` 与原 delayed/no-replacement TPA 完全一致；
- 最终 shadow frequency 参数与独立 source-only 参数最大绝对差为 0；
- 主 frequency 参数与未启用 shadow 的 TPA 最大绝对差为 0。

因此 shadow 不改变主实验，并且四个分支是实际 forecast-time 反事实，而不是标签
到达后的近似回放。正式结果位于
`results/tpa_shadow_frequency_forecast_0817/`。

### 13.2 四分支 MSE

| 方向/split | S0：shadow，无 online | S1：shadow+online | M0：main，无 online | M1：完整系统 |
|---|---:|---:|---:|---:|
| H1→H2 train | **0.821374** | 0.825880 | 0.841339 | 0.829836 |
| H1→H2 val | **0.475354** | 0.764251 | 0.467441 | 0.637958 |
| H1→H2 test | **0.370062** | 0.441012 | 0.425241 | 0.418114 |
| H2→H1 train | **0.656824** | 0.700976 | 0.670482 | 0.695787 |
| H2→H1 val | 0.528867 | 0.508902 | 0.534552 | **0.488727** |
| H2→H1 test | 0.708887 | 0.671899 | 0.700633 | **0.667150** |

### 13.3 作用分解

| 方向/split | 直接作用 `S1-S0` | frequency 轨迹 `M0-S0` | main 条件下 online `M1-M0` | 总作用 `M1-S0` |
|---|---:|---:|---:|---:|
| H1→H2 val | +0.288897 | -0.007913 | +0.170517 | +0.162604 |
| H1→H2 test | +0.070949 | +0.055178 | -0.007127 | +0.048052 |
| H2→H1 val | -0.019965 | +0.005685 | -0.045826 | -0.040141 |
| H2→H1 test | -0.036988 | -0.008254 | -0.033483 | -0.041737 |

正数表示增大 MSE，负数表示改善。由于 main 与 shadow 的 frequency 参数不同，
`S1-S0` 和 `M1-M0` 是两个不同条件效应，不能把各列机械相加；`M1-S0` 是完整
系统的精确总作用。

### 13.4 问题定位

H1→H2 的首要问题是 online prototype 的直接输出，而不只是入库时机：

- 在不受 online 训练影响的 shadow frequency 上，加入 online prototype 使 val
  从 0.475354 恶化到 0.764251（+60.77%），test 从 0.370062 恶化到
  0.441012（+19.17%）；
- val 中 95.05% 的样本、test 中 75.48% 的样本在加入 online correction 后变差；
- H1→H2 test 的 main frequency 学习轨迹还额外带来 +0.055178 MSE，说明原型
  同时改变了快速适配器的长期残差目标；
- 在已经被带偏的 main frequency 上，test 时 online correction 反而小幅补偿
  0.007127。这解释了为何只在同一个 main adapter 上关闭 online 会得到误导性结论。

H2→H1 呈现相反的长期复用：online prototype 在 train 上仍有害，但在 val/test
直接降低 0.019965/0.036988 MSE；test 的 frequency 轨迹也改善 0.008254，最终
相对 source-only 改善 0.041737（5.89%）。因此同一机制的方向不对称来自早期目标
模式是否会在后续 split 重现，而不是 optimizer 学习率变化。

结合上一节的表示诊断，H1→H2 online keys 平均 cosine 为 0.865、有效秩仅 1.70，
value 有效秩仅 2.67。shadow 实验进一步确认这些低可分辨、过度平滑的早期模式在
远期 val/test 被错误检索；下一批 admission 只能验证短期持续性，无法保证长期
复现。固定 gate 也未能识别该问题：H1→H2 val/test 的 online correction RMS
分别达到 0.404/0.317，而 H2→H1 仅为 0.163/0.168。

当前归因结论是：H1→H2 负迁移以“online prototype 表示/检索的直接错误”为主，
frequency 协同训练偏移是第二个独立问题；入库泄漏不是主因。后续应优先修复目标
域模式可分辨性和跨时间复现验证，再处理 frequency 与 prototype 的残差职责分离。

## 14. Softmax、Hard Top-1 与 Label Oracle 检索验证（2026-08-17）

### 14.1 诊断定义

本实验固定上一节的 source-only shadow frequency `S0` 和同一 online bank，仅改变
online value 的检索方式：

- `softmax`：现有 `softmax(10*cosine)` 混合全部 online values；
- `hard top-1`：每个样本、变量选择 query cosine 最大的一个 key/value；
- `oracle forced`：使用完整 horizon 标签，从 16 个单原型 gated corrections 中选择
  MSE 最低者；
- `oracle abstain`：在 forced oracle 基础上允许选择零 correction。

所有单原型 correction 仍使用同一个 cosine²×norm gate。Oracle 按样本、变量独立
选择，只用于判断 value 是否存在和 query 路由是否正确，不参与任何在线决策。
结果位于 `results/tpa_retrieval_oracle_0817/`。

### 14.2 检索 MSE

| 方向/split | S0 | softmax | hard top-1 | oracle forced | oracle abstain |
|---|---:|---:|---:|---:|---:|
| H1→H2 train | 0.821374 | 0.825880 | 0.846152 | 0.731912 | **0.726747** |
| H1→H2 val | 0.475354 | 0.764251 | 0.769461 | 0.456158 | **0.456110** |
| H1→H2 test | 0.370062 | 0.441012 | 0.452632 | 0.310273 | **0.310085** |
| H2→H1 train | 0.656824 | 0.700976 | 0.711847 | 0.603276 | **0.589771** |
| H2→H1 val | 0.528867 | 0.508902 | 0.513113 | 0.468920 | **0.468720** |
| H2→H1 test | 0.708887 | 0.671899 | 0.665148 | 0.606423 | **0.606243** |

### 14.3 路由统计

| 方向/split | softmax top-1 权重 | 等效参与原型数 | query top-1 与 oracle 一致率 | oracle 使用 online 的变量比例 |
|---|---:|---:|---:|---:|
| H1→H2 val | 0.478 | 8.19 | 19.10% | 21.38% |
| H1→H2 test | 0.477 | 8.17 | 20.43% | 25.85% |
| H2→H1 val | 0.212 | 12.47 | 14.31% | 48.40% |
| H2→H1 test | 0.203 | 12.54 | 20.60% | 51.17% |

16 个槽位的随机一致率为 6.25%。当前 query 不是完全随机，但约 14%～20% 的
top-1 一致率远不足以可靠路由。

### 14.4 原因判定

H1→H2 中 hard top-1 没有修复 softmax，反而使 test 从 0.441012 恶化到
0.452632。也就是说，多 value 混合不是首要原因；在 query 路由错误时，softmax
平均反而缓冲了错误 top-1 的幅度。

但同一组 values 在 oracle 路由下可使 H1→H2 test 从 source-only 的 0.370062
降到 0.310085，改善 16.21%；val 也可降到 0.456110。由此可以排除“online
values 整体无效”这一假设。库内确实保存了有用 correction，实际系统只是无法根据
当前 query 选中它们。

H2→H1 test 的 hard top-1 比 softmax 好 0.006751，说明软混合在该方向有次要
损失；但 hard 的 0.665148 与 oracle 的 0.606243 仍有巨大差距，主要瓶颈依然是
query/key 路由，而不是混合公式。

结合目标 anchors 的逐变量 query 有效秩 1.06、online key 有效秩 1.70 和平均
key cosine 0.865，当前最终结论为：

```text
主要根因：目标域 query 不可分，无法建立 query -> useful value 的正确映射
直接表现：相似 key 下 softmax 混合多个 value，或 hard top-1 选错 value
次要限制：mean value 过度平滑、frequency 轨迹被错误 correction 带偏
```

因此下一阶段不应只把 softmax 换成 top-1，也不应仅对 key 做几何正交。更直接的
方向是利用 delayed labels 产生的 oracle-best slot 作为监督，训练一个独立的目标域
online router；source query 和 source bank 继续冻结。这样直接优化“哪个 value 对
当前样本有效”，不需要新增相似度、novelty 或 energy 阈值。
