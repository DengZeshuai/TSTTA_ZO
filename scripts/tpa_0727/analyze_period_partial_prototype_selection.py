#!/usr/bin/env python3
"""Aggregate period-aware partial correction selection diagnostics."""
from pathlib import Path
import argparse, csv, json, math

MODELS = ["PatchTST", "DLinear"]
DIRECTIONS = ["ETTh1_to_ETTh2", "ETTh2_to_ETTh1", "ETTm1_to_ETTm2", "ETTm2_to_ETTm1"]

def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields=[]
    for row in rows:
        for key in row:
            if key not in fields: fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)

def find_files(root):
    found=[]
    for path in root.rglob("period-partial-prototype-selection-diagnostics.json"):
        model=next((x for x in MODELS if x in path.parts), None)
        if model is None:
            config_path=path.parent / "config.yaml"
            if config_path.exists():
                config=config_path.read_text(encoding="utf-8")
                model=next((x for x in MODELS if f"NAME: {x}" in config), None)
        direction=next((x for x in DIRECTIONS if x in path.parts), None)
        if model and direction:
            found.append((model,direction,path))
    # Prefer an explicitly model-qualified result directory when an earlier
    # smoke test left a legacy unqualified copy under the same root.
    unique = {}
    for item in found:
        key = (item[0], item[1])
        if key not in unique or item[0] in item[2].parts:
            unique[key] = item
    return sorted(unique.values(), key=lambda x:(MODELS.index(x[0]), DIRECTIONS.index(x[1])))

def fmt(x,d=6):
    if x is None or x=="": return "n/a"
    try:
        if not math.isfinite(float(x)): return "n/a"
        return f"{float(x):.{d}f}"
    except (TypeError,ValueError): return str(x)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,required=True); ap.add_argument("--docs",type=Path,default=None); args=ap.parse_args()
    summaries=[]; sample_rows=[]; period_rows=[]; batch_rows=[]; period_stats_rows=[]
    for model,direction,path in find_files(args.root):
        payload=json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "ok":
            continue
        base=payload.get("baseline",{})
        for item in payload.get("selection",{}).get("methods",[]):
            summaries.append({"model":model,"direction":direction,**base,**item})
        for row in payload.get("sample_rows",[]): sample_rows.append({"model":model,"direction":direction,**row})
        for row in payload.get("by_period",[]): period_rows.append({"model":model,"direction":direction,**row})
        payload_batches=payload.get("batches",[])
        for row in payload_batches: batch_rows.append({"model":model,"direction":direction,**row})
        ps=[int(row.get("period_effective",0)) for row in payload_batches if row.get("period_effective") is not None]
        if ps:
            ps_sorted=sorted(ps); mid=len(ps)//2
            median=(ps_sorted[mid] if len(ps)%2 else (ps_sorted[mid-1]+ps_sorted[mid])/2)
            period_stats_rows.append({"model":model,"direction":direction,"n_batches":len(ps),"mean_period":sum(ps)/len(ps),"median_period":median,"min_period":min(ps),"max_period":max(ps)})
    write_csv(args.root/"period_partial_prototype_selection_summary.csv",summaries)
    write_csv(args.root/"period_partial_prototype_selection_samples.csv",sample_rows)
    write_csv(args.root/"period_partial_prototype_selection_by_period.csv",period_rows)
    write_csv(args.root/"period_partial_prototype_selection_batches.csv",batch_rows)
    write_csv(args.root/"period_partial_prototype_selection_period_stats.csv",period_stats_rows)
    lines=["# TPA Period-aware Partial Correction Prototype Selection", "", f"Result root: `{args.root}`", "", "运行入口示例：`GPU_ID=2 MODEL=PatchTST PRED_LEN=720 CHECKPOINT_ROOT=/linyuanping/dzs/data/Electric_vehicles_dataset/checkpoints RESULT_ROOT=./results/tpa_period_partial_selection_20260830_models/PatchTST bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 online_period_partial_selection`。新 variant 只打开 `TTA.TPA.PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC=True`，默认值为 False，旧命令行为不变。实现位于 `tta/tpa.py` 的 `_make_period_partial_pre_record`、`_finalize_period_partial_record`、`_period_partial_correction_report`；汇总脚本为 `scripts/tpa_0727/analyze_period_partial_prototype_selection.py`。", "", "这是 shadow-only 的 post-hoc 诊断。正式 online separate retrieval、online gate、frequency adapter、dynamic period、partial loss 和 ADJUST_PRED 均未被改写。construction 的前 50% 样本拟合 K=16 additive values，并用同一 construction assignment 的 q centroid 作为诊断 key；future 中只使用当前 batch sample 0 的前 effective P 个 GT 计算 partial action。", "", "## Scoring implementation", "", "对 construction correction `C_i=Y_gt-(Y_base+Delta_source+Delta_frequency_shadow)` 做 MiniBatchKMeans，得到固定 additive values `v_j`；同一聚类的 q 均值归一化为 `k_j`。每个 future batch 的因果观测为 `C_obs=Y_gt[0,:P]-(Y_base+Delta_source+Delta_frequency_pre)[0,:P]`，OFF 分数为 `D_0=MSE(C_obs,0)`，slot 分数为 `D_j=MSE(C_obs, v_j[:P])`。本次脚本在 gate 开启时使用正式 gate 后的候选 correction 计算 `D_j`，gate 公式仍是 `relu(cos(q,k_j))^2 * ||Y_base+Delta_source||/(||Y_base+Delta_source||+||v_j||+eps)`；raw 与 gated 的 batch-level 最优分数均保留。qTopK 仅用最新样本 `q[-1]` 的跨变量平均 cosine 做粗筛，然后在 OFF+TopK 中按 partial MSE 选 slot，没有加权和或新阈值。", "", "## Batch time semantics", "", "每个动态 batch 的 sample 0 是最早 forecast origin，sample i 相对 sample 0 前移 i 个 raw time steps；B=P+1 时最后一个样本是当前 batch 最新 origin（最后截断 batch 以实际最后样本为准）。sample 0 的前 P 个目标已经在当前时刻可观测，因此 `C_obs = Y_gt[0,:P] - (Y_base+Delta_source+Delta_frequency_pre)[0,:P]` 是因果 partial evidence。`ADJUST_PRED` 对 sample i 用更新后预测替换 `P-i:H`，prefix `[0:P-i)` 保留更新前结果。q 粗筛使用当前 batch 最新样本的 `q[-1]`，没有假设 `q[0]` 是最新状态。", "", "## Future selection results", "", "OFF 是更新后 shadow frequency reference、关闭 online correction 的 MSE；Current-q 是同一批次正式 online soft retrieval 的 MSE；partial 方法在 pre-update 选择 slot，再分别将同一 slot 的 correction 施加到 pre-update reference 和实际 formal adapter 更新后的 shadow reference；这两个数值都是 counterfactual 评估，selected action 没有反馈进正式 adapter optimizer。Additive Full-GT Oracle 是不可部署的全 horizon GT 上界。", "", "| Model | Direction | OFF | Current-q | Partial-only post | qTop4 post | qTop8 post | qTop16 post | Full-GT oracle |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    grouped={}
    for row in summaries: grouped[(row["model"],row["direction"],row["method"])] = row
    for model in MODELS:
        for direction in DIRECTIONS:
            if (model,direction,"off") not in grouped: continue
            def get(method,field="mse"):
                return fmt(grouped.get((model,direction,method),{}).get(field))
            lines.append(f"| {model} | {direction} | {get('off')} | {get('current_q')} | {get('partial_only')} | {get('qtop4_partial')} | {get('qtop8_partial')} | {get('qtop16_partial')} | {get('oracle')} |")
    lines += ["", "## Model averages", "", "| Model | OFF | Current-q | Partial-only | qTop4 | qTop8 | Full-GT oracle |", "|---|---:|---:|---:|---:|---:|---:"]
    for model in MODELS:
        def avg(method):
            vals=[float(x["mse"]) for x in summaries if x["model"]==model and x["method"]==method]
            return sum(vals)/len(vals) if vals else None
        lines.append(f"| {model} | {fmt(avg('off'))} | {fmt(avg('current_q'))} | {fmt(avg('partial_only'))} | {fmt(avg('qtop4_partial'))} | {fmt(avg('qtop8_partial'))} | {fmt(avg('oracle'))} |")
    all_avg = {}
    for method in ["off", "current_q", "partial_only", "qtop4_partial", "qtop8_partial", "oracle"]:
        vals=[float(x["mse"]) for x in summaries if x["method"]==method]
        all_avg[method]=sum(vals)/len(vals) if vals else None
    lines += ["", "All eight task average: " + ", ".join(f"{label}={fmt(all_avg[method])}" for label,method in [("OFF","off"),("Current-q","current_q"),("Partial-only","partial_only"),("qTop4","qtop4_partial"),("qTop8","qtop8_partial"),("Full-GT oracle","oracle")]) + ".", "", "## Selection quality", "", "`on_ratio` 是选中非 OFF slot 的比例；harmful-use 表示选中 slot 的 post-adapter full-horizon MSE 高于 OFF；match/contains 使用 full-horizon oracle action 做事后诊断。", "", "| Model | Direction | Method | post MSE | pre-adapter MSE | gain vs OFF | on ratio | positive precision | harmful rate | partial/oracle match |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:"]
    for row in summaries:
        if row.get("method") in {"off","current_q","oracle"}: continue
        lines.append(f"| {row['model']} | {row['direction']} | {row['method']} | {fmt(row.get('mse_partial_select_post_adapter'))} | {fmt(row.get('mse_partial_select_pre_adapter'))} | {fmt(row.get('gain_vs_off'))} | {fmt(row.get('on_ratio'),3)} | {fmt(row.get('positive_use_precision'),3)} | {fmt(row.get('harmful_use_rate'),3)} | {fmt(row.get('partial_to_oracle_top1_match'),3)} |")
    lines += ["", "## Adapter complementarity", "", "pre/post 只表示同一 selected correction 施加到更新前 reference 和实际 formal adapter 更新后的 shadow reference；由于本轮不把 selected action 反馈到 optimizer，post-pre 不是“选中 prototype 监督 adapter”的因果实验，只能作为 adapter 轨迹下的辅助诊断。", "", "| Model | Direction | Method | pre-adapter selected | post-adapter selected | delta(post-pre) |", "|---|---|---|---:|---:|---:"]
    for row in summaries:
        if row.get("method") not in {"partial_only","qtop4_partial","qtop8_partial","qtop16_partial"}: continue
        pre=row.get("mse_partial_select_pre_adapter"); post=row.get("mse_partial_select_post_adapter")
        delta=(float(post)-float(pre)) if pre is not None and post is not None else None
        lines.append(f"| {row['model']} | {row['direction']} | {row['method']} | {fmt(pre)} | {fmt(post)} | {fmt(delta)} |")
    lines += ["", "## Period buckets", "", "P 不由本实验人为修改；以下按实际 effective P 汇总。", "", "| Model | Direction | P | Method | n | post MSE | gain vs OFF | on ratio | harmful rate |", "|---|---|---:|---|---:|---:|---:|---:|---:"]
    for row in period_rows:
        lines.append(f"| {row['model']} | {row['direction']} | {row.get('period_effective')} | {row.get('method')} | {row.get('n_samples')} | {fmt(row.get('mse_post'))} | {fmt(row.get('gain_vs_off'))} | {fmt(row.get('on_ratio'),3)} | {fmt(row.get('harmful_use_rate'),3)} |")
    lines += ["", "## Dynamic period statistics", "", "| Model | Direction | batches | mean P | median P | min P | max P |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in period_stats_rows:
        lines.append(f"| {row['model']} | {row['direction']} | {row['n_batches']} | {fmt(row.get('mean_period'),2)} | {fmt(row.get('median_period'),2)} | {fmt(row.get('min_period'),0)} | {fmt(row.get('max_period'),0)} |")
    lines += ["", "## Interpretation", "", "- Partial-only 若明显优于 Current-q/OFF，说明动态周期的短期 correction feedback 比冻结 q 更适合作为 correction-mode evidence。", "- qTop4/qTop8 若优于 Partial-only，说明 q/key 仍有 coarse filtering 能力；若更差，则 q 过滤会排除 partial feedback 识别出的正确 slot。", "- Full-GT Oracle 与 partial 方法之间的差距是 selection error + gate/固定 value 误差的上界诊断；future GT 只用于事后评估，未参与 causal action。", "- 只有在 construction-only values + period partial action 在 future 稳定取得正 gain 后，才值得把同样 selector 接入真实 online bank。", ""]
    report="\n".join(lines)
    out=args.root/"period_partial_prototype_selection_report.md"; out.write_text(report,encoding="utf-8")
    if args.docs:
        args.docs.parent.mkdir(parents=True,exist_ok=True); args.docs.write_text(report,encoding="utf-8")
    print(f"processed {len(summaries)} method rows from {len(find_files(args.root))} diagnostics")
if __name__=="__main__": main()
