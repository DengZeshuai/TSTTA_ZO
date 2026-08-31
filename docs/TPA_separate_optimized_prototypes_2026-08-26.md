# TPA Separate Retrieval 在线原型简化实验（2026-08-26）

## 1. 本轮范围

本轮停止使用 unified retrieval，恢复 source bank 与 online bank 分别 softmax：

```text
Y_final = Y_base + Delta_source + Delta_online + Delta_frequency
```

online value 固定为 source 尚未解释的稳定残差：

```text
r_online = Y_gt - Y_base - Delta_source
```

不修改 gate、query network、orthogonal loss、phase alignment、replacement、跨批次
pending candidate，也不增加阈值。online bank 最多16个，填满后停止提出候选。

## 2. 三种 online candidate

### Separate mean

```text
k = normalize(mean(q))
v = mean(r_online)
```

### Separate mean-init + Optim-10

以上述 mean key/value 初始化，只优化候选 `k,v` 10步。backbone、query、source bank和
已保存 online bank 全部冻结。

### Separate sample-init + Optim-10

用当前完整预测路径（frequency correction 在候选优化期间冻结）：

```text
Y_current = Y_base + Delta_source + Delta_online_saved + Delta_frequency
```

计算每个 recent 样本的 MSE，选择最大者：

```text
i_star = argmax_i MSE(Y_memory_i, Y_gt_i)
k(0) = q_i_star
v(0) = r_online_i_star
```

随后只优化候选 `k,v` 10步。`Delta_frequency` 不属于候选 value，但会作为
逐样本冻结上下文参与 recent MSE、sample 选择和 replay MSE；历史 anchor 保存该样本预测时的
frequency correction。

## 3. Replay admission

当前 recent batch 用于初始化和候选优化；准入恢复旧 mean 的组成：当前 recent batch 加已有历史 anchors：

```text
L_old = mse(Y_base + Delta_source + Delta_online_saved + Delta_frequency)
L_new = mse(Y_base + Delta_source + Delta_online_saved+candidate + Delta_frequency)
```

仅当 `L_new < L_old` 时提交。Replay 按 sample id 去重；第一批仍可使用当前 recent 样本判断，随后样本进入
anchor buffer。没有 improvement threshold。

## 4. 记录字段

每次候选更新 JSON 包括：

- `recent_mse_before`
- `recent_mse_after`
- `replay_old_mse`
- `replay_new_mse`
- `accepted`
- `online_count`
- `candidate_value_rms`
- 初始化方式、优化步数和候选学习率

## 5. 运行命令

统一实验环境：PatchTST、H=720、seed=0、目标流为 train+val+test；使用产生历史 0.6739/0.6448 结果的 `./checkpoints/PatchTST` 权重。

Separate mean：

```bash
RESULT_ROOT=./results/tpa_separate_optimized_final_0826 CHECKPOINT_ROOT=./checkpoints GPU_ID=0 MODEL=PatchTST PRED_LEN=720 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_separate_mean_no_replace
```

Separate mean-init + Optim-10：

```bash
RESULT_ROOT=./results/tpa_separate_optimized_final_0826 CHECKPOINT_ROOT=./checkpoints GPU_ID=0 MODEL=PatchTST PRED_LEN=720 PROTOTYPE_OPT_STEPS=10 PROTOTYPE_OPT_LR=0.01 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_separate_mean_optim10_no_replace
```

Separate sample-init + Optim-10：

```bash
RESULT_ROOT=./results/tpa_separate_optimized_final_0826 CHECKPOINT_ROOT=./checkpoints GPU_ID=0 MODEL=PatchTST PRED_LEN=720 PROTOTYPE_OPT_STEPS=10 PROTOTYPE_OPT_LR=0.01 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_separate_sample_optim10_no_replace
```

反向实验将命令中的 `ETTh1 ETTh2` 改为 `ETTh2 ETTh1`。

## 6. 验证状态

- Python syntax：通过。
- runner shell syntax：通过。
- `pytest -q tests/test_tpa_memory.py`：30 passed，2 subtests passed。
- PatchTST、H=720、seed=0、双向真实实验：完成。

## 7. Overall MSE

| 方法 | ETTh1→ETTh2 | ETTh2→ETTh1 |
|---|---:|---:|
| Source only | 0.676018 | 0.642988 |
| Separate mean | 0.975031 | 0.867293 |
| Separate mean-init + Optim-10 | **0.954279** | **0.836769** |
| Separate sample-init + Optim-10 | 1.038457 | 0.893562 |

mean-init 相对 separate mean：

- H1→H2：降低 0.020752（2.13%）。
- H2→H1：降低 0.030524（3.52%）。

sample-init 相对 separate mean：

- H1→H2：升高 0.063426（变差 6.51%）。
- H2→H1：升高 0.026269（变差 3.03%）。

## 8. 分段 MSE

| 方向/方法 | train | val | test |
|---|---:|---:|---:|
| H1→H2 Separate mean | 1.082904 | 0.940671 | 0.633417 |
| H1→H2 Mean-init Optim-10 | 1.072630 | 0.881210 | 0.614857 |
| H1→H2 Sample-init Optim-10 | 1.181001 | 0.892210 | 0.687890 |
| H2→H1 Separate mean | 0.975459 | 0.580610 | 0.776979 |
| H2→H1 Mean-init Optim-10 | 0.939086 | 0.545615 | 0.771313 |
| H2→H1 Sample-init Optim-10 | 1.006403 | 0.588780 | 0.805056 |

## 9. Candidate 汇总

| 方向/方法 | 提出/保存 | recent MSE 前→后 | replay old→new（均值） | value RMS |
|---|---:|---:|---:|---:|
| H1→H2 Separate mean | 18/16 | 0.385149→0.385149 | 0.419008→0.355779 | 0.570687 |
| H1→H2 Mean-init Optim-10 | 20/16 | 0.374576→0.367556 | 0.426787→0.369248 | 0.621723 |
| H1→H2 Sample-init Optim-10 | 21/16 | 0.397594→0.385316 | 0.501871→0.445460 | 0.765237 |
| H2→H1 Separate mean | 17/16 | 0.480729→0.480729 | 0.566951→0.495802 | 0.725872 |
| H2→H1 Mean-init Optim-10 | 17/16 | 0.462841→0.450634 | 0.552800→0.485099 | 0.774078 |
| H2→H1 Sample-init Optim-10 | 16/16 | 0.514702→0.494085 | 0.600083→0.543528 | 0.958586 |

所有方法在 online bank 达到16个后均停止产生 candidate，没有 replacement。

## 10. 两项结论

1. **Separate mean 没有恢复到 0.6739/0.6448。** 实测为
   0.975031/0.867293，且明显差于 source only。代码与运行配置确认 source/online
   分别 Softmax，value 确认为 `Y-Y_base-Delta_source`。
2. **Mean-init Optim-10 在相同 separate retrieval 下优于 mean，但提升不足以使方案有效；**
   sample-init Optim-10 双向均差于 mean。

历史目标值来源核查：`0.6739179/0.64480895` 对应的旧实现实际通过 `make_bank()`
合并 source/online 后做共同 Softmax，且旧 value 来自当时的 `Y_final-Y_base`，
并非本轮 source-relative residual。因此这两个数不能作为严格 separate retrieval 的复现目标。


## 11. 旧 mean 方法精确复跑（2026-08-27）

### 11.1 精确定义

本节的 `legacy_mean` 与上述 separate 方法不同：

```text
先使用 delayed labels 更新 frequency adapter
Y_current = Y_base + Delta_joint_bank + Delta_frequency
k_new = normalize(mean(q_recent))
v_new = mean(Y_current - Y_base)
```

source 与 online prototype 合并后使用一个 Softmax。真实标签不直接生成 value，只用于
`recent + anchor` replay 的候选准入。online bank 最多16个，填满后停止生成，不替换。

### 11.2 Overall MSE

PatchTST 使用 `./checkpoints/PatchTST`；DLinear 使用
`./checkpoints/tpa_static_models_0821/DLinear`。其余设置均为 H=720、seed=0、
目标 train+val+test 连续流。

| 模型 | 方法 | ETTh1→ETTh2 | ETTh2→ETTh1 |
|---|---|---:|---:|
| PatchTST | Source only | 0.676018 | **0.642988** |
| PatchTST | Legacy mean | **0.673918** | 0.644809 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | Legacy mean | 0.660313 | 0.626259 |

相对各自 source-only：

- PatchTST H1→H2：legacy mean 改善 0.002100（0.31%）。
- PatchTST H2→H1：legacy mean 变差 0.001821（0.28%）。
- DLinear H1→H2：legacy mean 变差 0.012514（1.93%）。
- DLinear H2→H1：legacy mean 变差 0.002330（0.37%）。

### 11.3 分段 MSE

| 模型/方向/方法 | train | val | test |
|---|---:|---:|---:|
| PatchTST H1→H2 Source only | 0.821374 | 0.475354 | 0.370062 |
| PatchTST H1→H2 Legacy mean | 0.825157 | 0.452433 | 0.368280 |
| PatchTST H2→H1 Source only | 0.656824 | 0.528867 | 0.708887 |
| PatchTST H2→H1 Legacy mean | 0.657268 | 0.529447 | 0.716745 |
| DLinear H1→H2 Source only | 0.772625 | 0.462708 | 0.397823 |
| DLinear H1→H2 Legacy mean | 0.787095 | 0.463395 | 0.415350 |
| DLinear H2→H1 Source only | 0.648722 | 0.506447 | 0.655001 |
| DLinear H2→H1 Legacy mean | 0.654706 | 0.489164 | 0.664208 |

DLinear H2→H1 的 validation 有改善，但 train/test 的下降使 overall 仍变差。

### 11.4 Candidate 写入

| 模型/方向 | 提出数 | 保存数 | 首次保存 sample | 填满 sample |
|---|---:|---:|---:|---:|
| PatchTST H1→H2 | 65 | 16 | 901 | 2560 |
| PatchTST H2→H1 | 18 | 16 | 96 | 941 |
| DLinear H1→H2 | 123 | 16 | 1193 | 4600 |
| DLinear H2→H1 | 20 | 16 | 96 | 1015 |

PatchTST 双向复跑分别得到 `0.67391789/0.64480895`，与历史结果精确一致，
证明 legacy 路径恢复正确。结果表明该旧方法的收益具有模型和方向依赖性，并不是稳定的
在线知识增益：四组迁移中只有 PatchTST H1→H2 获得很小的 overall 改善。

### 11.5 命令

```bash
RESULT_ROOT=./results/tpa_legacy_mean_0827 CHECKPOINT_ROOT=./checkpoints MODEL=PatchTST PRED_LEN=720 GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_no_replace

RESULT_ROOT=./results/tpa_legacy_mean_0827/DLinear_p720 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 MODEL=DLinear PRED_LEN=720 GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_no_replace
```

反向实验交换 ETTh1 与 ETTh2。DLinear source-only 使用相同命令，将最后一个参数改为
`source_only`。


## 12. 只替换 Value 为标签残差（2026-08-27）

### 12.1 唯一改动

`legacy_label_mean` 与 `legacy_mean` 保持相同的 frequency-first 顺序、mean key、
source/online joint Softmax、replay、16槽无替换和超参数。唯一变化是：

```text
legacy_mean:
v_new = mean(Y_final - Y_base)

legacy_label_mean:
v_new = mean(Y_gt - Y_base)
```

### 12.2 Overall MSE

| 模型 | 方法 | ETTh1→ETTh2 | ETTh2→ETTh1 |
|---|---|---:|---:|
| PatchTST | Source only | 0.676018 | 0.642988 |
| PatchTST | Legacy model-delta mean | **0.673918** | **0.644809** |
| PatchTST | Label-delta mean | 0.894551 | 0.779599 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | Legacy model-delta mean | 0.660313 | 0.626259 |
| DLinear | Label-delta mean | 0.869854 | 0.814234 |

label-delta 相对旧 model-delta：

- PatchTST H1→H2：MSE 增加 0.220633（变差32.74%）。
- PatchTST H2→H1：MSE 增加 0.134790（变差20.90%）。
- DLinear H1→H2：MSE 增加 0.209541（变差31.73%）。
- DLinear H2→H1：MSE 增加 0.187975（变差30.01%）。

### 12.3 分段 MSE

| 模型/方向 | train | val | test |
|---|---:|---:|---:|
| PatchTST H1→H2 | 1.005360 | 0.816255 | 0.586635 |
| PatchTST H2→H1 | 0.867970 | 0.516799 | 0.734394 |
| DLinear H1→H2 | 0.969945 | 0.812382 | 0.578470 |
| DLinear H2→H1 | 0.897743 | 0.602316 | 0.735095 |

### 12.4 Candidate 与 Value 尺度

| 模型/方向 | 提出/保存 | 填满 sample | 旧 value RMS | 标签 value RMS | RMS倍率 |
|---|---:|---:|---:|---:|---:|
| PatchTST H1→H2 | 19/16 | 654 | 0.185944 | 0.600583 | 3.23× |
| PatchTST H2→H1 | 17/16 | 892 | 0.084351 | 0.726132 | 8.61× |
| DLinear H1→H2 | 18/16 | 629 | 0.191310 | 0.548540 | 2.87× |
| DLinear H2→H1 | 17/16 | 892 | 0.115650 | 0.722518 | 6.25× |

标签 value 在当前 replay 上平均都能降低损失，但长期 MSE 全面恶化。原因是完整标签残差
尺度显著更大，候选又在目标流早期快速填满；短期 replay 无法验证后续模式。固定720步
修补被 joint retrieval 广泛使用，并与持续更新的 frequency correction 发生修补重叠。

结论：在当前 joint Softmax + frequency adapter 框架下，不能直接把 value 替换为
`Y_gt-Y_base`。标签知识本身更真实，但必须先解决修补尺度、frequency 重叠或长期验证问题。

### 12.5 命令

```bash
RESULT_ROOT=./results/tpa_legacy_label_mean_0827 CHECKPOINT_ROOT=./checkpoints MODEL=PatchTST PRED_LEN=720 GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_label_mean_no_replace

RESULT_ROOT=./results/tpa_legacy_label_mean_0827/DLinear_p720 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 MODEL=DLinear PRED_LEN=720 GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_label_mean_no_replace
```


## 13. 满槽 replay 替换与两种 value 定义（2026-08-27）

### 13.1 为什么此前是“16 槽、无替换”

这不是 TPA 的固有限制，而是上一轮受控消融的显式设置：在线 bank 未满时直接增加，达到 16 个后停止，避免 replacement 与 value 定义同时变化。当前代码原本仍保留满槽替换能力。本轮新增两个运行入口，恢复该能力：

- `tpa_legacy_mean_replace`：`v=mean(Y_final-Y_base)`；
- `tpa_legacy_label_mean_replace`：`v=mean(Y_gt-Y_base)`。

两者都保持旧方法的 frequency-first 更新顺序、source/online unified Softmax、16 个在线槽，以及 recent batch + 64 个多样化历史 anchors 的 replay。bank 未满时严格要求加入候选后的 replay MSE 更低；bank 满后，在“旧 16 槽 + candidate”中找余弦相似度最高的一对，只尝试删除这一对中的两个成员，选择 replay MSE 严格低于原 bank 的方案。没有 FIFO，也没有额外收益阈值。

### 13.2 实验设置

- 模型：PatchTST、DLinear；
- 迁移：ETTh1→ETTh2、ETTh2→ETTh1；
- `pred_len=720`，`seed=0`；
- 评估流：目标域 train + val + test；
- 其余学习率、adapter 与 checkpoint 均沿用对应旧方法实验。

### 13.3 Overall MSE

| 模型 | 方法 | H1→H2 | H2→H1 |
|---|---|---:|---:|
| PatchTST | Source only | 0.676018 | 0.642988 |
| PatchTST | `Y_final-Y_base`, 无替换 | **0.673918** | 0.644809 |
| PatchTST | `Y_final-Y_base`, replay 替换 | 0.705236 | 0.665111 |
| PatchTST | `Y_gt-Y_base`, 无替换 | 0.894551 | 0.779599 |
| PatchTST | `Y_gt-Y_base`, replay 替换 | 0.849420 | 0.765169 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | `Y_final-Y_base`, 无替换 | 0.660313 | 0.626259 |
| DLinear | `Y_final-Y_base`, replay 替换 | 0.695971 | 0.634155 |
| DLinear | `Y_gt-Y_base`, 无替换 | 0.869854 | 0.814234 |
| DLinear | `Y_gt-Y_base`, replay 替换 | 0.790264 | 0.749329 |

### 13.4 替换行为

| 模型/迁移 | value | 候选数 | 满槽尝试数 | 实际替换数 | 已接受 value RMS 均值 | 累计局部 replay 降幅 |
|---|---|---:|---:|---:|---:|---:|
| PatchTST H1→H2 | `Y_final-Y_base` | 344 | 279 | 128 | 0.2714 | 0.2305 |
| PatchTST H1→H2 | `Y_gt-Y_base` | 344 | 325 | 295 | 0.6059 | 7.5450 |
| PatchTST H2→H1 | `Y_final-Y_base` | 460 | 442 | 183 | 0.5260 | 0.3618 |
| PatchTST H2→H1 | `Y_gt-Y_base` | 460 | 443 | 415 | 0.7589 | 4.8045 |
| DLinear H1→H2 | `Y_final-Y_base` | 344 | 221 | 90 | 0.2946 | 0.2493 |
| DLinear H1→H2 | `Y_gt-Y_base` | 344 | 326 | 311 | 0.5857 | 6.8003 |
| DLinear H2→H1 | `Y_final-Y_base` | 460 | 440 | 135 | 0.3016 | 0.2572 |
| DLinear H2→H1 | `Y_gt-Y_base` | 460 | 443 | 425 | 0.5798 | 4.7374 |

“累计局部 replay 降幅”是各次接受事件的 `baseline_replay_mse-best_replay_mse` 之和；由于每次 replay 集和 bank 状态都变化，它不能当作 overall MSE 的直接改变量。

### 13.5 结论

1. replay 替换确实正常工作，槽满后会持续提出候选，并非“生成但无法写入”。
2. `Y_final-Y_base` 的无替换版本仍是 PatchTST H1→H2 最好结果；启用替换后四组都退化，说明当前小型、随时间变化的 replay 上的一步局部收益不能保证未来完整流收益。
3. `Y_gt-Y_base` 的替换版比其无替换版四组都好，但仍显著差于 source only。它的 value RMS 更大，且几乎每个满槽候选都被接受；这是因为它保存完整目标残差，同时最终预测仍叠加 source、已有 online 与 frequency 修正，容易重复补偿。
4. 因而本轮不支持把 `Y_gt-Y_base` 作为旧 unified 方法的 value；也不支持在现有 replay 判据下默认启用持续替换。当前最稳妥基线仍是 `Y_final-Y_base` + 16 槽无替换。

### 13.6 运行命令

```bash
# PatchTST
RESULT_ROOT=./results/tpa_legacy_replacement_0827 CHECKPOINT_ROOT=./checkpoints MODEL=PatchTST PRED_LEN=720 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_replace
RESULT_ROOT=./results/tpa_legacy_replacement_0827 CHECKPOINT_ROOT=./checkpoints MODEL=PatchTST PRED_LEN=720 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_label_mean_replace

# DLinear（方向参数可换为 ETTh2 ETTh1）
RESULT_ROOT=./results/tpa_legacy_replacement_0827/DLinear_p720 \
CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 MODEL=DLinear PRED_LEN=720 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_replace
```


## 14. `Y_final-Y_base` mean 初始化 + Optim-10 + 无替换（2026-08-27）

### 14.1 实现

新增 `legacy_optimized_mean`，与 `legacy_mean` 保持完全相同的：

- frequency-first delayed-label 更新顺序；
- source/online unified Softmax；
- candidate value 来源 `Y_final-Y_base`；
- recent + diverse-anchor replay；
- 16 个在线槽，填满后停止，不替换。

唯一变化是 candidate 初始化后，只对临时 `k_c,v_c` 使用 Adam 优化 10 steps，学习率 0.01。backbone、query network、source prototypes、已保存 online prototypes 和 frequency adapter 均不参与 candidate optimizer。

```text
k0 = normalize(mean(q_recent))
v0 = mean(Y_final - Y_base)
(k*, v*) = Optim-10(final prediction MSE on recent batch)
```

运行入口：`tpa_legacy_mean_optim10_no_replace`。

### 14.2 Overall MSE

| 模型 | 方法 | H1→H2 | H2→H1 |
|---|---|---:|---:|
| PatchTST | Source only | 0.676018 | **0.642988** |
| PatchTST | Legacy mean | **0.673918** | 0.644809 |
| PatchTST | Legacy mean-init + Optim-10 | 0.682729 | 0.656046 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | Legacy mean | 0.660313 | 0.626259 |
| DLinear | Legacy mean-init + Optim-10 | 0.671192 | 0.641462 |

Optim-10 相对直接 mean 的 MSE 变化：

- PatchTST H1→H2：`+0.008811`；
- PatchTST H2→H1：`+0.011237`；
- DLinear H1→H2：`+0.010879`；
- DLinear H2→H1：`+0.015203`。

四组全部退化，Optim-10 也全部差于 source only。

### 14.3 分段 MSE

| 模型/方向 | Legacy mean train/val/test | Optim-10 train/val/test |
|---|---:|---:|
| PatchTST H1→H2 | 0.825157 / 0.452433 / 0.368280 | 0.821145 / 0.493150 / 0.389877 |
| PatchTST H2→H1 | 0.657268 / 0.529447 / 0.716745 | 0.670787 / 0.549850 / 0.710861 |
| DLinear H1→H2 | 0.787095 / 0.463395 / 0.415350 | 0.796433 / 0.497922 / 0.407952 |
| DLinear H2→H1 | 0.654706 / 0.489164 / 0.664208 | 0.666252 / 0.516990 / 0.679535 |

### 14.4 Candidate 行为

| 模型/方向 | 提出/保存 | Optim-10 填满 sample | Legacy mean 填满 sample | 接受 value RMS | 平均 recent MSE 优化前→后 |
|---|---:|---:|---:|---:|---:|
| PatchTST H1→H2 | 21/16 | 704 | 2560 | 0.1422 | 0.5307→0.5142 |
| PatchTST H2→H1 | 16/16 | 859 | 941 | 0.1932 | 0.7647→0.7369 |
| DLinear H1→H2 | 19/16 | 654 | 4600 | 0.1738 | 0.5031→0.4863 |
| DLinear H2→H1 | 16/16 | 859 | 1015 | 0.2111 | 0.7637→0.7340 |

### 14.5 结论

Optim-10 在四组中都成功降低了用于优化的 recent-batch MSE，但没有转化成长期收益。最明显的问题是候选接受率提高、在线槽过早填满：PatchTST H1→H2 和 DLinear H1→H2 分别从 sample 2560/4600 提前到 704/654。由于 candidate 在 recent batch 上优化，而 immediate replay 又包含同一个 recent batch，准入分数存在训练/验证重叠；在无替换设置下，早期目标模式一旦填满 16 槽便永久固定。

因此当前结果不支持直接使用该 Optim-10 版本，也不能仅凭 recent loss 下降判断在线原型质量。下一步若继续优化 candidate，首先应把 candidate 的优化样本与准入验证样本分开，再讨论优化步数或学习率；单纯增加优化强度预计会进一步增强早期拟合。

### 14.6 命令

```bash
# PatchTST，反向实验交换 ETTh1 与 ETTh2
RESULT_ROOT=./results/tpa_legacy_optim10_0827 CHECKPOINT_ROOT=./checkpoints \
MODEL=PatchTST PRED_LEN=720 PROTOTYPE_OPT_STEPS=10 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 \
  tpa_legacy_mean_optim10_no_replace

# DLinear
RESULT_ROOT=./results/tpa_legacy_optim10_0827/DLinear_p720 \
CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 MODEL=DLinear PRED_LEN=720 \
PROTOTYPE_OPT_STEPS=10 \
  bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 \
  tpa_legacy_mean_optim10_no_replace
```


## 15. 多样化 replay 独立准入实验（2026-08-27）

### 15.1 修改后的准入集合

候选仍使用当前 recent batch 生成/优化，但准入不再直接计算 `recent + replay`。当前实现先把 recent 样本逐个送入历史多样化 anchor buffer 的临时副本，再只使用筛选后保留的 64 个样本计算：

```text
R_eval = DiverseSelect(R_history ∪ B_recent, capacity=64)
accept iff L(M ∪ {candidate}; R_eval) < L(M; R_eval)
```

因此 recent 可以参与竞争，但不会被无条件全部加入验证集。所有实验日志中的 `replay_mode=diverse_filtered`，且 `replay_size=64`。

### 15.2 Overall MSE

| 模型 | 方法 | H1→H2 | H2→H1 |
|---|---|---:|---:|
| PatchTST | Source only | **0.676018** | **0.642988** |
| PatchTST | Mean，无替换 | 0.677216 | 0.644434 |
| PatchTST | Mean，替换 | 0.697459 | 0.666685 |
| PatchTST | Mean+Optim-10，无替换 | 0.685956 | 0.656046 |
| PatchTST | Mean+Optim-10，替换 | 0.718117 | 0.674285 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | Mean，无替换 | 0.664650 | 0.627724 |
| DLinear | Mean，替换 | 0.666060 | 0.644200 |
| DLinear | Mean+Optim-10，无替换 | 0.674116 | 0.641462 |
| DLinear | Mean+Optim-10，替换 | 0.669695 | 0.655612 |

### 15.3 Candidate 行为与结论

| 模型/方向 | Mean 无替换 提出/接受 | Mean 替换 接受/实际替换 | Optim 无替换 提出/接受 | Optim 替换 接受/实际替换 |
|---|---:|---:|---:|---:|
| PatchTST H1→H2 | 110/16 | 88/72 | 36/16 | 89/73 |
| PatchTST H2→H1 | 19/16 | 64/48 | 16/16 | 100/84 |
| DLinear H1→H2 | 202/16 | 46/30 | 30/16 | 105/89 |
| DLinear H2→H1 | 19/16 | 103/87 | 16/16 | 129/113 |

结论清晰：四个任务中都是直接 mean + 无替换最好；Optim-10 全部差于 mean；持续替换也全部差于对应无替换版本。多样化 replay 消除了 raw recent 在准入集中的直接重复，却没有解决局部 replay 改善与未来全流性能不一致的问题。频繁替换尤其会改变后续所有检索权重和 frequency-adapter 的适配轨迹，因此一次局部有利的替换不保证长期有利。

与旧 `recent + anchors` mean 无替换相比，多样化独立准入在 PatchTST H1→H2 从 0.673918 变为 0.677216，说明旧结果中的小幅收益确有一部分来自 recent 在准入判断中的偏置；但本轮更严格的验证方式仍值得保留，因为它更接近真正的历史泛化检查。

## 16. Source/Online 分开 Softmax 与 online-only gate（2026-08-27）

### 16.1 设置

本阶段固定使用第 15 节最好的生成策略：legacy mean、`Y_final-Y_base` value、多样化 replay 独立准入、16 槽无替换。仅改变检索：source 和 online 分别 Softmax，source correction 不经过 gate；online correction 可选固定 gate：

```text
Y_final = Y_base + Delta_source + g_online * Delta_online + Delta_frequency
g_online = ReLU(weighted_cosine)^2
           * safe_norm / (safe_norm + online_norm + eps)
```

它同时考虑匹配方向和修正幅值，不增加可学习模块或人工阈值。

### 16.2 Overall MSE

| 模型 | 方法 | H1→H2 | H2→H1 |
|---|---|---:|---:|
| PatchTST | Source only | 0.676018 | **0.642988** |
| PatchTST | Unified mean，无替换 | 0.677216 | 0.644434 |
| PatchTST | Separate，无 gate | 0.721554 | 0.656982 |
| PatchTST | Separate + online gate | **0.674654** | 0.644117 |
| DLinear | Source only | **0.647798** | **0.623930** |
| DLinear | Unified mean，无替换 | 0.664650 | 0.627724 |
| DLinear | Separate，无 gate | 0.688551 | 0.648782 |
| DLinear | Separate + online gate | 0.664790 | 0.626594 |

### 16.3 Gate 与反事实诊断

| 模型/方向 | 平均 gate | 无 gate MSE | Gate MSE | 固定 source-only shadow | Gate shadow with-online |
|---|---:|---:|---:|---:|---:|
| PatchTST H1→H2 | 0.566 | 0.721554 | 0.674654 | 0.676018 | 0.672739 |
| PatchTST H2→H1 | 0.385 | 0.656982 | 0.644117 | 0.642988 | 0.641628 |
| DLinear H1→H2 | 0.572 | 0.688551 | 0.664790 | 0.647798 | 0.671002 |
| DLinear H2→H1 | 0.352 | 0.648782 | 0.626594 | 0.623930 | 0.626751 |

`shadow` 使用冻结的对照 frequency adapter，因此能隔离在线修正本身；主分支的 frequency adapter 会随最终预测继续变化，`main_without_online` 不是 source-only 的固定基线。

Gate 将在线分支的平均尺度压到约 0.35–0.57，四组都大幅优于 separate 无 gate，证明分开 Softmax 后直接以权重 1 叠加 online correction 会过度校准。PatchTST 两个方向的固定 shadow 上，gate 后在线修正都略有直接收益；但 DLinear 两个方向仍有直接负收益，说明 gate 只能限制伤害，不能修复不正确的 online value 或 query-value 对应关系。

### 16.4 最终判断

1. “多样化 replay 独立准入”已按要求实现，但它没有使 Optim-10 或 replacement 获益；mean + 无替换仍是更可靠基线。
2. Separate retrieval 本身不能保证安全。由于当前 online value 是 `Y_final-Y_base`，其中已经含 source/frequency/既有 online 修正，把它作为独立 online 分支再次相加存在语义重复，无 gate 时四组全部严重下降。
3. 固定 online-only gate 有效解决了大部分过度校准，并让 PatchTST H1→H2 略优于 source-only；但未在四组稳定超过 source-only，因此目前不能认为在线知识机制已普遍有效。
4. 下一轮若继续 separate retrieval，最优先的单变量实验应是把 online value 改成“source 已修正之后仍剩余的残差”，同时保留当前 gate；不应先继续增加优化步数、替换规则或新阈值。

### 16.5 运行入口

```bash
# 第一阶段四组：mean/Optim-10 × 无替换/替换
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_diverse_no_replace
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_mean_diverse_replace
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_optim10_diverse_no_replace
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_optim10_diverse_replace

# 第二阶段：separate Softmax，无 gate / online-only gate
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_separate_diverse_no_gate_no_replace
bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_legacy_separate_diverse_gate_no_replace
```


## 17. Legacy separate value 定义诊断（2026-08-27）

### 17.1 实验控制

本轮固定 PatchTST/DLinear、预测长度 720、ETTh1→ETTh2 和 ETTh2→ETTh1、seed=0、source/online separate Softmax、当前 online-only gate、多样化 replay 独立准入、16 槽无替换、frequency adapter 更新时序/学习率/步数和 candidate 生成时机。唯一变量是 legacy_separate_mean 的 value：

- final_minus_base：Y_final - Y_base；
- final_minus_base_source：Y_final - Y_base - Delta_source；
- gt_minus_base_source：Y_gt - Y_base - Delta_source。

新增配置 TTA.TPA.LEGACY_VALUE_MODE，默认仍为 final_minus_base；不关闭 online bank，不改变 replay、replacement、gate 或 frequency 更新。

### 17.2 Overall MSE

| 模型 | value 定义 | H1→H2 | H2→H1 |
|---|---|---:|---:|
| PatchTST | final_minus_base | 0.674654 | **0.644117** |
| PatchTST | final_minus_base_source | **0.673664** | 0.644621 |
| PatchTST | gt_minus_base_source | 0.700788 | 0.657273 |
| DLinear | final_minus_base | 0.664790 | **0.626594** |
| DLinear | final_minus_base_source | **0.644565** | 0.627539 |
| DLinear | gt_minus_base_source | 0.671564 | 0.642863 |

相对 final_minus_base，去掉 source correction 的变化为 PatchTST H1→H2 -0.000990、H2→H1 +0.000503，DLinear H1→H2 -0.020225、H2→H1 +0.000945。GT residual 四组均退化。

### 17.3 Train/Val/Test MSE

| 模型/方向 | final_minus_base | final_minus_base_source | gt_minus_base_source |
|---|---:|---:|---:|
| PatchTST H1→H2 | 0.821435/0.459025/0.378701 | 0.816719/0.474314/0.374418 | 0.840080/0.505094/0.411002 |
| PatchTST H2→H1 | 0.658231/0.536753/0.702293 | 0.657142/0.531681/0.713919 | 0.697009/0.497076/0.678977 |
| DLinear H1→H2 | 0.782000/0.527062/0.393998 | 0.766262/0.465916/0.399055 | 0.793307/0.475559/0.443253 |
| DLinear H2→H1 | 0.650070/0.504075/0.667291 | 0.653363/0.504883/0.660190 | 0.684408/0.476115/0.664811 |

顺序均为 train/val/test。

### 17.4 Value 尺度与 residual 相似性

以下为所有 proposed candidate 的平均值，mean channel L2 为先沿 horizon 求 L2、再沿变量求均值：

| 模型/方向 | value 定义 | mean abs | RMS | mean channel L2 | std | proposed/accepted |
|---|---|---:|---:|---:|---:|---:|
| PatchTST H1→H2 | final_minus_base | 0.1625 | 0.1981 | 4.684 | 0.1602 | 105/16 |
| PatchTST H1→H2 | final_minus_base_source | 0.0174 | 0.0232 | 0.511 | 0.0226 | 26/16 |
| PatchTST H1→H2 | gt_minus_base_source | 0.3794 | 0.5653 | 13.016 | 0.5001 | 70/16 |
| PatchTST H2→H1 | final_minus_base | 0.1239 | 0.1400 | 3.573 | 0.1076 | 20/16 |
| PatchTST H2→H1 | final_minus_base_source | 0.0351 | 0.0539 | 1.065 | 0.0509 | 16/16 |
| PatchTST H2→H1 | gt_minus_base_source | 0.4401 | 0.5882 | 13.988 | 0.5167 | 47/16 |
| DLinear H1→H2 | final_minus_base | 0.1446 | 0.1883 | 4.352 | 0.1639 | 124/16 |
| DLinear H1→H2 | final_minus_base_source | 0.0275 | 0.0387 | 0.787 | 0.0346 | 39/16 |
| DLinear H1→H2 | gt_minus_base_source | 0.3418 | 0.5104 | 11.602 | 0.4421 | 57/16 |
| DLinear H2→H1 | final_minus_base | 0.1899 | 0.2096 | 5.264 | 0.1387 | 21/16 |
| DLinear H2→H1 | final_minus_base_source | 0.0336 | 0.0509 | 1.000 | 0.0459 | 17/16 |
| DLinear H2→H1 | gt_minus_base_source | 0.4453 | 0.5889 | 14.101 | 0.5064 | 43/16 |

model residual 定义为 (Y_final-Y_base)-Delta_source，GT residual 定义为 Y_gt-Y_base-Delta_source。两者平均 cosine/correlation：

| 模型/方向 | cosine | centered correlation |
|---|---:|---:|
| PatchTST H1→H2 | 0.1156 | 0.0877 |
| PatchTST H2→H1 | 0.0929 | 0.1385 |
| DLinear H1→H2 | 0.0679 | 0.0445 |
| DLinear H2→H1 | 0.1251 | 0.1965 |

### 17.5 结论

- final_minus_base 的 value 确实包含 source correction；在 separate retrieval 下存在重复语义。
- final_minus_base_source 在 H1→H2 有效，尤其 DLinear 从 0.664790 降到 0.644565；但 H2→H1 没有稳定改善。
- final_minus_base_source 的幅值约为 final_minus_base 的五分之一到十分之一，可能已经把在线动态 correction 压得过小。
- GT residual 幅值约大一个数量级，四组均退化；说明它把短期误差、相位偏移和标签噪声写入了固定 value。
- model residual 与 GT residual 的 cosine 很低，因此 model-generated residual 不是 GT residual 的简单去噪版，而是经过当前 adapter 轨迹平滑后的可检索 correction。
- 当前阶段保留三种实现和日志，不修改 replacement、replay、gate、frequency 更新或检索结构。下一步应先判断 final_minus_base_source 的小幅 value 是否仍能表达足够的新模式知识。



## 18. ETTm1↔ETTm2 value 定义实验（2026-08-27）

### 18.1 设置

按上下文将本轮“m1 和 m1”解释为 ETTm1↔ETTm2。实验使用 DLinear、H=96、seed=0；ETTm1 checkpoint 为既有 `tpa_analysis_0813` 模型，ETTm2 checkpoint 为本轮以相同 DLinear 配置训练得到的模型。两张卡分别使用 GPU2/3。三种 legacy separate value 的 source/online 检索、gate、replay、候选时序和 16 槽无替换设置完全一致；另跑 `base_static` 和 `source_static` 作为原始模型/离线原型对照。

### 18.2 Overall 与 split MSE

下表的 overall 按 train/val/test 样本数加权，括号内为 train/val/test：

| 方向 | 方法 | overall | train / val / test |
|---|---|---:|---:|
| ETTm1→ETTm2 | base_static | 0.218532 | 0.253522 / 0.169465 / 0.162389 |
|  | source_static | 0.218803 | 0.252542 / 0.171750 / 0.164407 |
|  | final_minus_base | 0.216627 | 0.250317 / 0.171989 / 0.159963 |
|  | final_minus_base_source | **0.213931** | **0.247051 / 0.170289 / 0.157990** |
|  | gt_minus_base_source | 0.216270 | 0.246877 / 0.177393 / 0.163118 |
| ETTm2→ETTm1 | base_static | 0.394191 | 0.348313 / 0.392112 / 0.534217 |
|  | source_static | 0.388292 | 0.343460 / 0.386242 / 0.525141 |
|  | final_minus_base | **0.315437** | 0.303642 / 0.296185 / 0.370155 |
|  | final_minus_base_source | 0.315453 | 0.304728 / **0.293774** / **0.369382** |
|  | gt_minus_base_source | 0.316867 | 0.305130 / 0.298234 / 0.370790 |

ETTm1→ETTm2 中，source correction 去重后的 value 比 `final_minus_base` 再降 0.002696；ETTm2→ETTm1 两者几乎持平（+0.000016）。GT residual 在两个方向均不是最佳。

### 18.3 Candidate value 统计

以下为所有 candidate 的均值；`cos/corr` 是 model residual 与 GT residual 的平均 cosine/correlation：

| 方向 | value | candidates/accepted | mean abs | RMS | std | channel L2 | cos / corr |
|---|---|---:|---:|---:|---:|---:|---:|
| m1→m2 | final_minus_base | 89/16 | 0.052689 | 0.063451 | 0.050251 | 0.556161 | 0.0276 / -0.0052 |
|  | final_minus_base_source | 16/16 | 0.000136 | 0.000212 | 0.000196 | 0.001618 | 0.0452 / -0.0128 |
|  | gt_minus_base_source | 22/16 | 0.162336 | 0.223785 | 0.180254 | 1.782268 | 0.1283 / 0.0616 |
| m2→m1 | final_minus_base | 156/16 | 0.039047 | 0.047830 | 0.038798 | 0.399773 | 0.2320 / 0.2027 |
|  | final_minus_base_source | 16/16 | 0.000263 | 0.000351 | 0.000299 | 0.003185 | 0.0321 / 0.0202 |
|  | gt_minus_base_source | 42/16 | 0.188387 | 0.253204 | 0.208901 | 2.144662 | 0.0774 / 0.0361 |

`final_minus_base_source` 的 value 在 ETTm 两个方向都比 `final_minus_base` 小约两个数量级，并不代表没有收益：它避免了 source correction 重复叠加，且在 m1→m2 上取得最佳 overall。GT residual 大而噪，且与 model residual 的相关性低，说明直接写入标签误差会把短期相位/噪声固化到 value。

### 18.4 原始 DLinear 参数对照

ETTm1 和 ETTm2 的原始 DLinear checkpoint 均为 `Linear_Seasonal` 与 `Linear_Trend` 两个 96×96 线性层及 bias，总参数量均为 **18,624**：

~~~text
2 × (96×96 + 96) = 18,624
~~~

迁移测试期间该 backbone 冻结，三种 value 实验没有改变这 18,624 个参数。TPA 的 query/static/frequency 校准器另有约 31,492 个可训练参数，最大 16 个 online 槽是额外的 buffer（16×7×32 key + 16×7×96 value = 14,336 个数值），不属于原始 DLinear backbone。`base_static` 与 `source_static` 的差异来自是否启用离线 source correction，而不是 DLinear 参数被修改。

### 18.5 本轮判断

1. ETTm1→ETTm2 上，`final_minus_base_source` 是三种 value 中最优，较 base_static 降低 0.004601；ETTm2→ETTm1 上，在线 value 两种 model-generated 定义均大幅优于 base/source static，但 source subtraction 尚未带来额外收益。
2. ETTm 的结论与 ETTh 类似：GT residual 一致性和性能都更差；model-generated residual 更适合当前 frequency-adapter 轨迹，但是否去掉 source correction 依赖迁移方向。
3. 当前不能宣称某一个 value 在所有方向统一最优；后续应优先观察 `final_minus_base_source` 的极小幅值是否导致在线库几乎只靠 gate/频率分支起作用，再决定是否调整 value 缩放或优化步数。

### 18.6 结果位置

完整 split metrics、prototype updates、shadow diagnostics 和 csv 位于 `results/tpa_value_definition_0827/ETTm_DLinear_p96/`。


### 18.7 Shadow 归因：在线 value 的直接作用

本轮开启的 shadow frequency counterfactual 将“同一主 frequency adapter 下关闭 online prototype”作为直接对照。overall 结果如下（delta 为开启 online 后减去关闭 online，负值才是收益）：

| 方向 | value | main without online | main with online | online direct delta | shadow direct delta |
|---|---|---:|---:|---:|---:|
| m1→m2 | final_minus_base | 0.215840 | 0.216627 | +0.000787 | +0.003488 |
|  | final_minus_base_source | 0.213932 | 0.213931 | **-0.000001** | -0.000001 |
|  | gt_minus_base_source | 0.216215 | 0.216270 | +0.000055 | +0.006691 |
| m2→m1 | final_minus_base | 0.317583 | 0.315437 | **-0.002146** | -0.000035 |
|  | final_minus_base_source | 0.315452 | 0.315453 | +0.000001 | +0.000001 |
|  | gt_minus_base_source | 0.316720 | 0.316867 | +0.000147 | +0.003787 |

因此，ETTm1→ETTm2 中 `final_minus_base_source` 的 overall 改善几乎全部来自 frequency adapter，在线槽本身没有可测的直接贡献；其极小 value 使在线 correction 近似为零。ETTm2→ETTm1 中 `final_minus_base` 的约 0.0021 MSE 改善才可归因于 online value，但 source-subtracted value 同样几乎没有直接作用。GT residual 在两个方向都给 shadow/main 带来正向 delta（伤害）。

这也解释了为何 value 幅值与最终 MSE 不能单独对应：当前频率适配器一直在线更新，且 `Y_final-Y_base-source` 在候选生成时主要反映频率分支；若不进一步隔离或增强 online value，不能把 m1→m2 的收益表述为“在线知识库学习成功”。


## 19. Online bank 持续更新策略实验（2026-08-27）

### 19.1 实验口径

固定 online value 为 `Y_final-Y_base-Delta_source`，保持 source/online separate Softmax、gate、frequency adapter 更新、replay 筛选和候选生成时序不变。A 为现有 16 槽填满后停止；B 为预热 16 个 delayed batches（约 1024 个样本）后开始保存，填满后停止；C 为填满后按 sample_id 最早的 slot 做 FIFO replacement；D 为填满后仅在与 candidate key 最相似的 slot 上试替换。C/D 都要求 replay 实际 MSE 严格下降才提交。A 使用第 18 节已有的同口径结果，B/C/D 使用新脚本入口。ETTm 没有 PatchTST checkpoint，因此 PatchTST 的 m1→m2、m2→m1 记为缺失；没有自行训练不一致模型。

### 19.2 Overall MSE

| 模型 | 方法 | H1→H2 | H2→H1 | m1→m2 | m2→m1 | 平均 |
|---|---|---:|---:|---:|---:|---:|
| PatchTST | 当前 A | 0.673664 | 0.644620 | — | — | 0.659142* |
|  | 预热 B | 0.674520 | **0.632195** | — | — | **0.653358*** |
|  | 顺序替换 C | 0.692009 | 0.631665 | — | — | 0.661837* |
|  | 最相似替换 D | 0.700668 | 0.633512 | — | — | 0.667090* |
| DLinear | 当前 A | 0.644565 | 0.627539 | **0.213931** | 0.315453 | 0.450372 |
|  | 预热 B | 0.648560 | **0.609833** | **0.213926** | 0.315412 | **0.446933** |
|  | 顺序替换 C | 0.651608 | 0.620747 | 0.218201 | **0.314743** | 0.451325 |
|  | 最相似替换 D | 0.657860 | 0.624383 | 0.215882 | 0.314776 | 0.453225 |

`*` PatchTST 平均只在两个 ETTh 方向上计算；DLinear 平均覆盖四个方向。

### 19.3 前后期 candidate value 与替换次数

前期/后期定义为 candidate 序列前 50% 与后 50% 的 `candidate_value_mean_abs` 均值：

| 模型/方向 | 方法 | 前期 abs | 后期 abs | 替换次数 |
|---|---|---:|---:|---:|
| PatchTST H1→H2 | A | 0.007695 | 0.027154 | 0 |
|  | B | 0.065187 | 0.074486 | 0 |
|  | C | 0.088394 | 0.172665 | 53 |
|  | D | 0.077347 | 0.181969 | 37 |
| PatchTST H2→H1 | A | 0.024572 | 0.045660 | 0 |
|  | B | 0.126123 | 0.109454 | 0 |
|  | C | 0.216701 | 0.413487 | 60 |
|  | D | 0.226141 | 0.384630 | 68 |
| DLinear H1→H2 | A | 0.008871 | 0.045111 | 0 |
|  | B | 0.044110 | 0.058604 | 0 |
|  | C | 0.077715 | 0.139542 | 43 |
|  | D | 0.063298 | 0.112188 | 63 |
| DLinear H2→H1 | A | 0.023878 | 0.042164 | 0 |
|  | B | 0.172669 | 0.122041 | 0 |
|  | C | 0.103749 | 0.209808 | 45 |
|  | D | 0.117241 | 0.172431 | 92 |
| DLinear m1→m2 | A | 0.000082 | 0.000190 | 0 |
|  | B | 0.000467 | 0.001244 | 0 |
|  | C | 0.029480 | 0.056672 | 183 |
|  | D | 0.022235 | 0.050015 | 161 |
| DLinear m2→m1 | A | 0.000187 | 0.000339 | 0 |
|  | B | 0.000457 | 0.001516 | 0 |
|  | C | 0.026073 | 0.096305 | 142 |
|  | D | 0.028807 | 0.077706 | 122 |

新 candidate 的后期幅值通常高于前期，支持“早期 adapter 尚未充分学习”的现象；但幅值变大并不等于替换后预测更好。

### 19.4 Online 开关归因

下表是主分支中开启 online 与关闭 online 的 overall MSE 差异（`on-off`，负值为收益）；括号为 shadow frequency 对照差异：

| 模型/方向 | 方法 A | 方法 B | 方法 C | 方法 D |
|---|---:|---:|---:|---:|
| PatchTST H1→H2 | +0.000735 (+0.001030) | -0.002722 (+0.001712) | +0.012308 (+0.033496) | +0.013505 (+0.050303) |
| PatchTST H2→H1 | +0.000001 (+0.000408) | -0.017791 (-0.005901) | -0.052825 (+0.020772) | -0.078513 (+0.041390) |
| DLinear H1→H2 | +0.000420 (+0.000526) | +0.002635 (+0.005034) | +0.001690 (+0.015175) | +0.016635 (+0.024278) |
| DLinear H2→H1 | -0.000100 (+0.000382) | -0.014425 (-0.001578) | -0.015230 (+0.006103) | -0.015384 (+0.005463) |
| DLinear m1→m2 | -0.000001 (-0.000001) | -0.000001 (-0.000001) | +0.001557 (+0.011044) | +0.001138 (+0.005029) |
| DLinear m2→m1 | +0.000001 (+0.000001) | -0.000052 (-0.000051) | -0.002860 (-0.000061) | -0.003694 (-0.000639) |

主分支 `on-off` 同时包含 online 与 frequency 轨迹耦合；shadow 更接近固定 frequency adapter 下 online 的直接贡献。C/D 在 ETTh 上主分支看似改善 H2→H1，但 shadow 仍为正，说明收益主要来自 frequency adapter 与 online 更新的耦合，而不是稳定的独立 online correction。

### 19.5 本轮判断

1. **预热假设得到部分支持，但不是普遍成立。** B 在 ETTh H2→H1 两个模型上明显优于 A，在 ETTm 两个方向基本持平；在 H1→H2 没有改善。因此，测试早期 prototype 不成熟确实存在，但其影响依赖迁移方向。
2. **持续更新比永久冻结更有潜力，但 FIFO 不是稳定解。** C 在 H2→H1 和 m2→m1 改善，在 H1→H2 和 m1→m2 退化；后期 candidate value 确实更大，但不代表更有效。
3. **最相似替换没有优于 FIFO。** D 在所有已运行方向都不优于 C，且 ETTh H1→H2 退化最大。仅按 key 相似度选择替换对象不足以保证 value 与 query 的预测对应关系。
4. 当前结果仍不能证明 online bank 带来了稳定独立收益：尤其 m1→m2 的 B 几乎完全等价于关闭 online 的 shadow；C/D 的 shadow 反而多为正。下一步若继续，只应优先研究“候选替换后固定 frequency counterfactual 的收益”或更严格的 online 独立归因，不应立即增加新的 value 或阈值。

### 19.6 运行入口与结果

四个新入口位于 `scripts/tpa_0727/run_etth_long_memory.sh`：

~~~text
online_current          # A: stop_when_full
online_warmup           # B: warmup_then_stop, 默认 16 batches
online_fifo_replace     # C: fifo_replace
online_similar_replace  # D: most_similar_replace
~~~

完整结果位于：

- `results/tpa_online_update_0827/ETTh_PatchTST_p720/`
- `results/tpa_online_update_0827/ETTh_DLinear_p720/`
- `results/tpa_online_update_0827/ETTm_DLinear_p96/`
