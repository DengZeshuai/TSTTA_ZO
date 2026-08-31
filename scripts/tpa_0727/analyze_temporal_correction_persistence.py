#!/usr/bin/env python3
"""Aggregate temporal correction persistence diagnostics."""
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
        w=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def find_files(root):
    out=[]
    for path in root.rglob("temporal-correction-persistence-diagnostics.json"):
        model=next((x for x in MODELS if x in path.parts),None)
        direction=next((x for x in DIRECTIONS if x in path.parts),None)
        if model and direction: out.append((model,direction,path))
    return sorted(out,key=lambda x:(MODELS.index(x[0]),DIRECTIONS.index(x[1])))

def fmt(x,d=6):
    if x is None or x=="": return "n/a"
    try:
        if not math.isfinite(float(x)): return "n/a"
        return f"{float(x):.{d}f}"
    except (TypeError,ValueError): return str(x)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",type=Path,required=True); ap.add_argument("--docs",type=Path,default=None); args=ap.parse_args()
    summaries=[]; lags=[]; segments=[]; baselines=[]
    for model,direction,path in find_files(args.root):
        d=json.loads(path.read_text(encoding="utf-8"))
        if d.get("status")!="ok": continue
        b=d.get("baseline",{}); delay=d.get("delay",{}); last=d.get("delayed_last_mode",{}); recent=d.get("delayed_recent_utility",{}).get("by_window",{})
        row={"model":model,"direction":direction,**b,**{f"delay_{k}":v for k,v in delay.items() if k not in {"mapping","label_rule"}},
             "mse_delayed_last":last.get("mse"),"gain_delayed_last":last.get("gain_vs_off"),
             "last_on_ratio":last.get("on_ratio"),"last_positive_precision":last.get("positive_precision"),"last_harmful_rate":last.get("harmful_rate"),"last_mean_realized_utility":last.get("mean_realized_utility")}
        for w,m in recent.items():
            row[f"mse_delayed_recent_L{w}"]=m.get("mse"); row[f"gain_delayed_recent_L{w}"]=m.get("gain_vs_off"); row[f"recent_L{w}_on_ratio"]=m.get("on_ratio"); row[f"recent_L{w}_positive_precision"]=m.get("positive_precision"); row[f"recent_L{w}_harmful_rate"]=m.get("harmful_rate"); row[f"recent_L{w}_mean_realized_utility"]=m.get("mean_realized_utility")
        row["recent_default_window"]=d.get("delayed_recent_utility",{}).get("default_window",16)
        summaries.append(row)
        for x in d.get("by_lag",[]): lags.append({"model":model,"direction":direction,**x})
        seg=d.get("mode_segments",{}); seg_row={"model":model,"direction":direction,**{k:v for k,v in seg.items() if k!="segments"}}
        dlabel=float(delay.get("d_label_raw_steps") or 0)
        if dlabel > 0:
            seg_row.setdefault("mean_length_over_d_label", (float(seg.get("mean_length_raw_steps")) / dlabel) if seg.get("mean_length_raw_steps") is not None else None)
            seg_row.setdefault("median_length_over_d_label", (float(seg.get("median_length_raw_steps")) / dlabel) if seg.get("median_length_raw_steps") is not None else None)
            seg_row.setdefault("max_length_over_d_label", (float(seg.get("max_length_raw_steps")) / dlabel) if seg.get("max_length_raw_steps") is not None else None)
        segments.append(seg_row)
    write_csv(args.root/"temporal_correction_persistence_summary.csv",summaries)
    write_csv(args.root/"temporal_correction_persistence_by_lag.csv",lags)
    write_csv(args.root/"temporal_correction_persistence_segments.csv",segments)
    lines=["# TPA Temporal Correction Persistence / Delayed Memory Reuse Diagnostic","",f"Result root: `{args.root}`","","本报告是 shadow-only 诊断：不修改正式 source/online separate retrieval、gate、frequency adapter、online bank 或 query network。construction 的前半段拟合 K=16 additive correction，后半段只用于 future 评估。","","## Delayed-label mapping","", "代码中的标签触发条件是 `_adapt_with_full_ground_truth_if_available`: `cur_step >= prediction_start + DATA.PRED_LEN`。因此 `d_label` 使用配置中的原始预测长度；诊断再根据实际收集的 `sample_idx` 找到 `sample_idx <= current_idx - d_label` 的最新已标注历史样本。","", "| Model | Direction | raw d_label | sample stride | nominal record delay | observed gap mean | delayed coverage |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in summaries: lines.append(f"| {r['model']} | {r['direction']} | {fmt(r.get('delay_d_label_raw_steps'),0)} | {fmt(r.get('delay_sample_stride_raw_steps'),0)} | {fmt(r.get('delay_nominal_delay_records'),0)} | {fmt(r.get('delay_observed_delay_gap_mean'),1)} | {fmt(r.get('delayed_coverage'),3)} |")
    lines += ["", "## Main future comparison", "", "MSE_OFF 是关闭 additive online memory 的 shadow reference；Current-q 是正式 `shadow_with_online`；Additive oracle 是 construction-only correction 原型的上界；Delayed routes 只使用已满足 d_label 的历史 utility。", "", "| Model | Direction | OFF | Current-q | Additive oracle | Delayed last | Delayed recent L=16 | oracle gain | last gain | recent gain | last harmful | recent harmful |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summaries: lines.append(f"| {r['model']} | {r['direction']} | {fmt(r.get('mse_off_future'))} | {fmt(r.get('mse_current_q_future'))} | {fmt(r.get('mse_additive_oracle_future'))} | {fmt(r.get('mse_delayed_last'))} | {fmt(r.get('mse_delayed_recent_L16'))} | {fmt(r.get('gain_additive_oracle_future'))} | {fmt(r.get('gain_delayed_last'),5)} | {fmt(r.get('gain_delayed_recent_L16'),5)} | {fmt(r.get('last_harmful_rate'),3)} | {fmt(r.get('recent_L16_harmful_rate'),3)} |")
    lines += ["", "### Model-level averages", "", "| Model | OFF | Current-q | Additive oracle | Delayed last | Delayed recent L=16 |", "|---|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        mr=[r for r in summaries if r["model"]==model]
        if mr:
            def av(field):
                vals=[float(r[field]) for r in mr if r.get(field) is not None]
                return sum(vals)/len(vals) if vals else None
            lines.append(f"| {model} | {fmt(av('mse_off_future'))} | {fmt(av('mse_current_q_future'))} | {fmt(av('mse_additive_oracle_future'))} | {fmt(av('mse_delayed_last'))} | {fmt(av('mse_delayed_recent_L16'))} |")
    lines += ["", "总体八任务平均 | OFF={off} | Current-q={cur} | Additive oracle={oracle} | Delayed last={last} | Delayed recent L=16={recent} |".format(off=fmt(sum(float(r['mse_off_future']) for r in summaries)/len(summaries)), cur=fmt(sum(float(r['mse_current_q_future']) for r in summaries)/len(summaries)), oracle=fmt(sum(float(r['mse_additive_oracle_future']) for r in summaries)/len(summaries)), last=fmt(sum(float(r['mse_delayed_last']) for r in summaries)/len(summaries)), recent=fmt(sum(float(r['mse_delayed_recent_L16']) for r in summaries)/len(summaries)))]
    lines += ["", "## Delayed reuse behavior", "", "| Model | Direction | route | ON ratio | positive precision | harmful rate | mean realized utility |", "|---|---|---|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"| {r['model']} | {r['direction']} | last | {fmt(r.get('last_on_ratio'),3)} | {fmt(r.get('last_positive_precision'),3)} | {fmt(r.get('last_harmful_rate'),3)} | {fmt(r.get('last_mean_realized_utility'),5)} |")
        lines.append(f"| {r['model']} | {r['direction']} | recent L=16 | {fmt(r.get('recent_L16_on_ratio'),3)} | {fmt(r.get('recent_L16_positive_precision'),3)} | {fmt(r.get('recent_L16_harmful_rate'),3)} | {fmt(r.get('recent_L16_mean_realized_utility'),5)} |")
    lines += ["", "## Utility persistence by lag", "", "`lag` 使用原始 sample steps；由于样本是逐点收集，observed gap 通常等于该 lag。best-slot persistence 比较当前 future oracle action 与延迟历史 action（0=OFF）；utility correlation 是每个样本的 prototype utility 向量相关系数均值。", "", "| Model | Direction | lag | pairs | best-slot persistence | utility Pearson | utility Spearman | historical best positive | historical best harmful |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in lags: lines.append(f"| {x['model']} | {x['direction']} | {fmt(x.get('lag'),0)} | {fmt(x.get('pair_count'),0)} | {fmt(x.get('best_slot_persistence'),3)} | {fmt(x.get('utility_pearson'),3)} | {fmt(x.get('utility_spearman'),3)} | {fmt(x.get('historical_best_positive_ratio'),3)} | {fmt(x.get('historical_best_realized_harmful_ratio'),3)} |")
    lines += ["", "## Mode segment lengths", "", "oracle trajectory 的 slot 0 表示 OFF。raw segment length 用相邻 collected sample 的原始时间索引计算，并额外保留 record 数。", "", "| Model | Direction | segments | mean raw | median raw | max raw | mean/d_label | median/d_label | mean records | median records |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in segments: lines.append(f"| {x['model']} | {x['direction']} | {fmt(x.get('segment_count'),0)} | {fmt(x.get('mean_length_raw_steps'),1)} | {fmt(x.get('median_length_raw_steps'),1)} | {fmt(x.get('max_length_raw_steps'),0)} | {fmt(x.get('mean_length_over_d_label'),3)} | {fmt(x.get('median_length_over_d_label'),3)} | {fmt(x.get('mean_length_records'),1)} | {fmt(x.get('median_length_records'),1)} |")
    lines += ["", "## Interpretation guide", "", "- 如果 delayed last/recent 的 MSE 低于 OFF、gain 为正且 harmful rate 较低，说明过去已标注 correction 对当前仍有 persistence，真实 delayed-label memory reuse 有可行性。", "- 如果 utility correlation 或 slot persistence 较高但 delayed MSE 仍高，说明历史最佳 slot 的选择稳定性不等于 correction 数值仍然有效；应关注 value 的时间漂移。", "- 如果 delayed route 与 additive oracle 之间差距很大，说明瓶颈在延迟条件下的 action 选择或 value 持久性，而不是 additive bank 的表达上界。", "- 本轮不把诊断 oracle 直接接入正式 TSTTA；future GT 只用于构造/评估 utility，delayed route 的 action 只读取满足 d_label 的历史记录。", ""]
    report=args.root/"temporal_correction_persistence_report.md"; report.write_text("\n".join(lines),encoding="utf-8")
    if args.docs:
        args.docs.parent.mkdir(parents=True,exist_ok=True); args.docs.write_text(report.read_text(encoding="utf-8"),encoding="utf-8")
    print(f"processed {len(summaries)} diagnostics; {len(lags)} lag rows")

if __name__=="__main__": main()
