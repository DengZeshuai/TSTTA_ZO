#!/usr/bin/env bash
set -euo pipefail

# Chronological target train -> val -> test evaluation for long-term memory.
# The online frequency-adapter LR is fixed to the best value in the legacy
# scripts/coba_0408 transfer commands. Only knowledge-bank management changes.
#
# Usage:
#   RESULT_ROOT=./results/tpa_stable_residual_0814 GPU_ID=0 \
#     bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 frequency_only
#   GPU_ID=1 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 source_only
#   GPU_ID=2 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 coba32
#   GPU_ID=3 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_no_replace
#   GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_replace
#   GPU_ID=1 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_no_replace
#   GPU_ID=2 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_replace
#   GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_delayed_no_replace
#   GPU_ID=1 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_delayed_replace
#   GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_delayed_shadow_no_replace
#   GPU_ID=1 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 tpa_gated_delayed_utility_shadow_no_replace
#   GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 source_static
#   GPU_ID=1 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 source_gated_static
#   MODEL=DLinear PRED_LEN=720 CHECKPOINT_ROOT=./checkpoints/tpa_static_models_0821 \
#     RESULT_ROOT=./results/tpa_static_models_0821/DLinear_p720 GPU_ID=0 bash scripts/tpa_0727/run_etth_long_memory.sh ETTh1 ETTh2 source_gated_static

if [[ "$#" -ne 3 ]]; then
    echo "Usage: $0 SOURCE TARGET {frequency_only|source_only|coba32|tpa_legacy_mean_no_replace|tpa_legacy_mean_replace|tpa_legacy_mean_optim10_no_replace|tpa_legacy_mean_diverse_no_replace|tpa_legacy_mean_diverse_replace|tpa_legacy_optim10_diverse_no_replace|tpa_legacy_optim10_diverse_replace|tpa_legacy_separate_diverse_no_gate_no_replace|tpa_legacy_separate_diverse_gate_no_replace|tpa_legacy_separate_value_*|online_current|online_warmup|online_fifo_replace|online_similar_replace|online_warmup_replace_limit_*|online_warmup_value_alpha_*|online_distill_raw|online_distill_only|online_distill_rebase|online_fixed|online_recent_only|online_recent_replay|online_joint_kv|online_oracle_diagnostic|online_representation_oracle|online_correction_query_alignment|online_observable_state_utility|online_temporal_correction_persistence|online_period_partial_selection|tpa_legacy_label_mean_no_replace|tpa_legacy_label_mean_replace|tpa_separate_mean_no_replace|tpa_separate_mean_optim10_no_replace|tpa_separate_sample_optim10_no_replace|tpa_mean_unified_no_replace|tpa_optimized_unified_no_replace|tpa_optimized_unified_replace|tpa_no_replace|tpa_replace|tpa_gated_no_replace|tpa_gated_replace|tpa_gated_delayed_no_replace|tpa_gated_delayed_replace|tpa_gated_delayed_shadow_no_replace|tpa_gated_delayed_utility_no_replace|tpa_gated_delayed_utility_shadow_no_replace|base_static|source_static|source_gated_static}" >&2
    exit 2
fi

SOURCE="$1"
TARGET="$2"
VARIANT="$3"
GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-PatchTST}"
PRED_LEN="${PRED_LEN:-720}"
DISTILL_MODE="${DISTILL_MODE:-mean}"
RESULT_ROOT="${RESULT_ROOT:-./results/tpa_stable_residual_0814}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints}"
N_SOURCE="${N_SOURCE:-16}"
N_ONLINE="${N_ONLINE:-16}"
PROTOTYPE_OPT_STEPS="${PROTOTYPE_OPT_STEPS:-10}"
PROTOTYPE_OPT_LR="${PROTOTYPE_OPT_LR:-0.01}"
ONLINE_WARMUP_BATCHES="${ONLINE_WARMUP_BATCHES:-16}"
ONLINE_MAX_REPLACEMENTS="${ONLINE_MAX_REPLACEMENTS:--1}"
ONLINE_VALUE_UPDATE_ALPHA="${ONLINE_VALUE_UPDATE_ALPHA:-1.0}"
ONLINE_REPLACE_KEY="${ONLINE_REPLACE_KEY:-False}"
ONLINE_VALUE_TRAINING="${ONLINE_VALUE_TRAINING:-none}"
ORACLE_MEMORY_DIAGNOSTIC="${ORACLE_MEMORY_DIAGNOSTIC:-False}"
PROTOTYPE_REPRESENTATION_DIAGNOSTIC="${PROTOTYPE_REPRESENTATION_DIAGNOSTIC:-False}"
OBSERVABLE_STATE_UTILITY_DIAGNOSTIC="${OBSERVABLE_STATE_UTILITY_DIAGNOSTIC:-False}"
TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC="${TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC:-False}"
PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC="${PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC:-False}"
if [[ "${VARIANT}" == online_warmup_value_alpha_* ]]; then
    _ALPHA_NAME="${VARIANT#online_warmup_value_alpha_}"
    if [[ "${_ALPHA_NAME}" =~ ^(0|0\.[0-9]+|1(\.0*)?)$ ]]; then
        # yacs preserves the declared float type; normalize bare 0 to 0.0.
        if [[ "${_ALPHA_NAME}" == "0" ]]; then
            ONLINE_VALUE_UPDATE_ALPHA="0.0"
        else
            ONLINE_VALUE_UPDATE_ALPHA="${_ALPHA_NAME}"
        fi
    else
        echo "Invalid online value update alpha: ${_ALPHA_NAME}" >&2
        exit 2
    fi
fi
if [[ "${VARIANT}" == online_warmup_replace_limit_* ]]; then
    _LIMIT_NAME="${VARIANT#online_warmup_replace_limit_}"
    if [[ "${_LIMIT_NAME}" == "unlimited" ]]; then
        ONLINE_MAX_REPLACEMENTS=-1
    elif [[ "${_LIMIT_NAME}" =~ ^[0-9]+$ ]]; then
        ONLINE_MAX_REPLACEMENTS="${_LIMIT_NAME}"
    else
        echo "Invalid online replacement limit: ${_LIMIT_NAME}" >&2
        exit 2
    fi
fi
LEGACY_VALUE_MODE="final_minus_base"

case "${SOURCE}:${TARGET}" in
    ETTh1:ETTh2)
        OFFLINE_LR=0.05
        ONLINE_LR=0.01
        ;;
    ETTh2:ETTh1)
        OFFLINE_LR=0.01
        ONLINE_LR=0.03
        ;;
    ETTh1:ETTh1)
        OFFLINE_LR=0.05
        ONLINE_LR=0.01
        ;;
    ETTh2:ETTh2)
        OFFLINE_LR=0.01
        ONLINE_LR=0.03
        ;;
    ETTm1:ETTm2|ETTm2:ETTm1)
        # Existing ETTm1 source experiments use 1e-3 for both source and online updates.
        OFFLINE_LR=0.001
        ONLINE_LR=0.001
        ;;
    *)
        echo "Unsupported direction: ${SOURCE} -> ${TARGET}" >&2
        exit 2
        ;;
esac
if [[ -n "${OFFLINE_LR_OVERRIDE:-}" ]]; then
    OFFLINE_LR="${OFFLINE_LR_OVERRIDE}"
fi
if [[ -n "${ONLINE_LR_OVERRIDE:-}" ]]; then
    ONLINE_LR="${ONLINE_LR_OVERRIDE}"
fi

COMMON_ARGS=(
    SEED 0
    DATA.NAME "${SOURCE}"
    DATA.PRED_LEN "${PRED_LEN}"
    DATA.DOMAIN_SHIFT_TARGET "${TARGET}"
    MODEL.NAME "${MODEL}"
    MODEL.seq_len 96
    MODEL.pred_len "${PRED_LEN}"
    TRAIN.ENABLE False
    TRAIN.CHECKPOINT_DIR "${CHECKPOINT_ROOT}/${MODEL}/${SOURCE}_${PRED_LEN}"
    TEST.ENABLE False
    TTA.ENABLE True
    TTA.DOMAIN_SHIFT True
    TTA.EVAL_SPLITS "train,val,test"
    TTA.DUAL.BATCH_SIZE 64
    TTA.DUAL.GATING_INIT 0.01
    TTA.SOLVER.BASE_LR "${OFFLINE_LR}"
    TTA.DUAL.PRETRAIN_EPOCHS 1
    TTA.DUAL.PAAS True
    TTA.DUAL.ADJUST_PRED True
    TTA.DUAL.LOSS_NAME CoBA_Loss
    TTA.DUAL.QUERY_TYPE time-CI
    TTA.DUAL.LAMBDA_ORTHO 1.0
    TTA.DUAL.COBA_ONLINE_LR "${ONLINE_LR}"
    TTA.DUAL.CALI_INPUT_ENABLE False
    TTA.DUAL.CALI_OUTPUT_ENABLE True
    TTA.DUAL.COBA_ONLINE_ENABLED True
    TTA.VISUALIZE False
    DATA_LOADER.NUM_WORKERS 0
)

EFFECTIVE_DISTILL_MODE="${DISTILL_MODE}"
if [[ "${VARIANT}" == "online_distill_raw" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_separate_mean
    LEGACY_VALUE_MODE=final_minus_base_source
elif [[ "${VARIANT}" == "online_distill_only" ]]; then
    EFFECTIVE_DISTILL_MODE=distill_only
    LEGACY_VALUE_MODE=final_minus_base_source
elif [[ "${VARIANT}" == "online_distill_rebase" ]]; then
    EFFECTIVE_DISTILL_MODE=distill_rebase
    LEGACY_VALUE_MODE=final_minus_base_source
elif [[ "${VARIANT}" == "online_fixed" || "${VARIANT}" == "online_recent_only" || "${VARIANT}" == "online_recent_replay" || "${VARIANT}" == "online_joint_kv" || "${VARIANT}" == "online_oracle_diagnostic" || "${VARIANT}" == "online_representation_oracle" || "${VARIANT}" == "online_correction_query_alignment" || "${VARIANT}" == "online_observable_state_utility" || "${VARIANT}" == "online_temporal_correction_persistence" || "${VARIANT}" == "online_period_partial_selection" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_separate_mean
    LEGACY_VALUE_MODE=final_minus_base_source
elif [[ "${VARIANT}" == "online_current" || "${VARIANT}" == "online_warmup" || "${VARIANT}" == "online_fifo_replace" || "${VARIANT}" == "online_similar_replace" || "${VARIANT}" == online_warmup_replace_limit_* || "${VARIANT}" == online_warmup_value_alpha_* || "${VARIANT}" == "online_distill_raw" || "${VARIANT}" == "online_distill_only" || "${VARIANT}" == "online_distill_rebase" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_separate_mean
    LEGACY_VALUE_MODE=final_minus_base_source
elif [[ "${VARIANT}" == "tpa_legacy_mean_no_replace" || "${VARIANT}" == "tpa_legacy_mean_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_mean
elif [[ "${VARIANT}" == "tpa_legacy_mean_optim10_no_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_optimized_mean
elif [[ "${VARIANT}" == "tpa_legacy_separate_diverse_no_gate_no_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_gate_no_replace" || "${VARIANT}" == tpa_legacy_separate_value_* ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_separate_mean
    if [[ "${VARIANT}" == tpa_legacy_separate_value_* ]]; then
        LEGACY_VALUE_MODE="${VARIANT#tpa_legacy_separate_value_}"
    fi
elif [[ "${VARIANT}" == "tpa_legacy_label_mean_no_replace" || "${VARIANT}" == "tpa_legacy_label_mean_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=legacy_label_mean
elif [[ "${VARIANT}" == "tpa_separate_mean_no_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=mean
elif [[ "${VARIANT}" == "tpa_separate_mean_optim10_no_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=optimized_mean
elif [[ "${VARIANT}" == "tpa_separate_sample_optim10_no_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=optimized_sample
elif [[ "${VARIANT}" == "tpa_mean_unified_no_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=mean
elif [[ "${VARIANT}" == "tpa_optimized_unified_no_replace" || "${VARIANT}" == "tpa_optimized_unified_replace" ]]; then
    EFFECTIVE_DISTILL_MODE=optimized
fi
RESULT_VARIANT="${VARIANT}"
if [[ "${EFFECTIVE_DISTILL_MODE}" != "mean" && "${VARIANT}" != "coba32" ]]; then
    RESULT_VARIANT="${VARIANT}_${EFFECTIVE_DISTILL_MODE}"
fi
RESULT_DIR="${RESULT_ROOT}/${SOURCE}_to_${TARGET}/${RESULT_VARIANT}"
mkdir -p "${RESULT_DIR}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONUNBUFFERED=1

case "${VARIANT}" in
    coba32)
        conda run --no-capture-output -n tstta python main.py \
            "${COMMON_ARGS[@]}" \
            TTA.METHOD COBA \
            TTA.DUAL.CALI_NAME CoBA_TF_Adapter \
            TTA.DUAL.GCM_N_BASES 32 \
            RESULT_DIR "${RESULT_DIR}"
        ;;
    frequency_only|source_only|tpa_legacy_mean_no_replace|tpa_legacy_mean_replace|tpa_legacy_mean_optim10_no_replace|tpa_legacy_mean_diverse_no_replace|tpa_legacy_mean_diverse_replace|tpa_legacy_optim10_diverse_no_replace|tpa_legacy_optim10_diverse_replace|tpa_legacy_separate_diverse_no_gate_no_replace|tpa_legacy_separate_diverse_gate_no_replace|tpa_legacy_separate_value_*|online_current|online_warmup|online_fifo_replace|online_similar_replace|online_warmup_replace_limit_*|online_warmup_value_alpha_*|online_distill_raw|online_distill_only|online_distill_rebase|online_fixed|online_recent_only|online_recent_replay|online_joint_kv|online_oracle_diagnostic|online_representation_oracle|online_correction_query_alignment|online_observable_state_utility|online_temporal_correction_persistence|online_period_partial_selection|tpa_legacy_label_mean_no_replace|tpa_legacy_label_mean_replace|tpa_separate_mean_no_replace|tpa_separate_mean_optim10_no_replace|tpa_separate_sample_optim10_no_replace|tpa_mean_unified_no_replace|tpa_optimized_unified_no_replace|tpa_optimized_unified_replace|tpa_no_replace|tpa_replace|tpa_gated_no_replace|tpa_gated_replace|tpa_gated_delayed_no_replace|tpa_gated_delayed_replace|tpa_gated_delayed_shadow_no_replace|tpa_gated_delayed_utility_no_replace|tpa_gated_delayed_utility_shadow_no_replace|base_static|source_static|source_gated_static)
        BANK_MODE=source_online
        REPLACEMENT_ENABLED=True
        ONLINE_GATE_ENABLED=False
        DELAYED_ADMISSION_ENABLED=False
        SHADOW_FREQUENCY_DIAGNOSTIC=False
        UTILITY_ROUTING_ENABLED=False
        UTILITY_ROUTING_CAPACITY=128
        SOURCE_GATE_ENABLED=False
        STATIC_SOURCE_MODE=none
        QUERY_DIAGNOSTIC_ENABLED=False
        UNIFIED_RETRIEVAL_ENABLED=False
        HISTORICAL_REPLAY_ONLY=False
        DIVERSE_REPLAY_ONLY=False
        STOP_WHEN_FULL=False
        ONLINE_UPDATE_STRATEGY=legacy
        if [[ "${VARIANT}" == "tpa_legacy_mean_no_replace" || "${VARIANT}" == "tpa_legacy_mean_optim10_no_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_no_gate_no_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_gate_no_replace" || "${VARIANT}" == tpa_legacy_separate_value_* || "${VARIANT}" == "tpa_legacy_label_mean_no_replace" || "${VARIANT}" == "tpa_separate_mean_no_replace" || "${VARIANT}" == "tpa_separate_mean_optim10_no_replace" || "${VARIANT}" == "tpa_separate_sample_optim10_no_replace" ]]; then
            REPLACEMENT_ENABLED=False
            STOP_WHEN_FULL=True
        fi
        if [[ "${VARIANT}" == "tpa_legacy_mean_no_replace" || "${VARIANT}" == "tpa_legacy_mean_replace" || "${VARIANT}" == "tpa_legacy_mean_optim10_no_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_replace" || "${VARIANT}" == "tpa_legacy_label_mean_no_replace" || "${VARIANT}" == "tpa_legacy_label_mean_replace" ]]; then
            UNIFIED_RETRIEVAL_ENABLED=True
        elif [[ "${VARIANT}" == "tpa_mean_unified_no_replace" || "${VARIANT}" == "tpa_optimized_unified_no_replace" ]]; then
            REPLACEMENT_ENABLED=False
            UNIFIED_RETRIEVAL_ENABLED=True
            HISTORICAL_REPLAY_ONLY=True
        elif [[ "${VARIANT}" == "tpa_optimized_unified_replace" ]]; then
            UNIFIED_RETRIEVAL_ENABLED=True
            HISTORICAL_REPLAY_ONLY=True
        fi
        if [[ "${VARIANT}" == "tpa_legacy_mean_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_mean_diverse_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_no_replace" || "${VARIANT}" == "tpa_legacy_optim10_diverse_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_no_gate_no_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_gate_no_replace" || "${VARIANT}" == tpa_legacy_separate_value_* ]]; then
            DIVERSE_REPLAY_ONLY=True
        fi
        if [[ "${VARIANT}" == "base_static" || "${VARIANT}" == "source_static" || "${VARIANT}" == "source_gated_static" ]]; then
            BANK_MODE=source_only
            STATIC_SOURCE_MODE=source
            QUERY_DIAGNOSTIC_ENABLED=True
        fi
        if [[ "${VARIANT}" == "base_static" ]]; then
            STATIC_SOURCE_MODE=base
        elif [[ "${VARIANT}" == "source_gated_static" ]]; then
            SOURCE_GATE_ENABLED=True
        fi
        if [[ "${VARIANT}" == "frequency_only" ]]; then
            BANK_MODE=frequency_only
        elif [[ "${VARIANT}" == "source_only" ]]; then
            BANK_MODE=source_only
        elif [[ "${VARIANT}" == "tpa_no_replace" || "${VARIANT}" == "tpa_gated_no_replace" || "${VARIANT}" == "tpa_gated_delayed_no_replace" || "${VARIANT}" == "tpa_gated_delayed_shadow_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_shadow_no_replace" ]]; then
            REPLACEMENT_ENABLED=False
        fi
        if [[ "${VARIANT}" == "tpa_legacy_separate_diverse_gate_no_replace" || "${VARIANT}" == tpa_legacy_separate_value_* || "${VARIANT}" == "tpa_gated_no_replace" || "${VARIANT}" == "tpa_gated_replace" || "${VARIANT}" == "tpa_gated_delayed_no_replace" || "${VARIANT}" == "tpa_gated_delayed_replace" || "${VARIANT}" == "tpa_gated_delayed_shadow_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_shadow_no_replace" ]]; then
            ONLINE_GATE_ENABLED=True
        fi
        if [[ "${VARIANT}" == "tpa_gated_delayed_no_replace" || "${VARIANT}" == "tpa_gated_delayed_replace" || "${VARIANT}" == "tpa_gated_delayed_shadow_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_shadow_no_replace" ]]; then
            DELAYED_ADMISSION_ENABLED=True
        fi
        if [[ "${VARIANT}" == "tpa_legacy_separate_diverse_no_gate_no_replace" || "${VARIANT}" == "tpa_legacy_separate_diverse_gate_no_replace" || "${VARIANT}" == tpa_legacy_separate_value_* || "${VARIANT}" == "tpa_gated_delayed_shadow_no_replace" ]]; then
            SHADOW_FREQUENCY_DIAGNOSTIC=True
        fi
        if [[ "${VARIANT}" == "tpa_gated_delayed_utility_no_replace" || "${VARIANT}" == "tpa_gated_delayed_utility_shadow_no_replace" ]]; then
            UTILITY_ROUTING_ENABLED=True
        fi
        if [[ "${VARIANT}" == "tpa_gated_delayed_utility_shadow_no_replace" ]]; then
            SHADOW_FREQUENCY_DIAGNOSTIC=True
        fi
        if [[ "${VARIANT}" == "online_current" || "${VARIANT}" == "online_warmup" || "${VARIANT}" == "online_fifo_replace" || "${VARIANT}" == "online_similar_replace" || "${VARIANT}" == online_warmup_replace_limit_* || "${VARIANT}" == online_warmup_value_alpha_* || "${VARIANT}" == "online_distill_raw" || "${VARIANT}" == "online_distill_only" || "${VARIANT}" == "online_distill_rebase" || "${VARIANT}" == "online_fixed" || "${VARIANT}" == "online_recent_only" || "${VARIANT}" == "online_recent_replay" || "${VARIANT}" == "online_joint_kv" || "${VARIANT}" == "online_oracle_diagnostic" || "${VARIANT}" == "online_representation_oracle" || "${VARIANT}" == "online_correction_query_alignment" || "${VARIANT}" == "online_observable_state_utility" || "${VARIANT}" == "online_temporal_correction_persistence" || "${VARIANT}" == "online_period_partial_selection" ]]; then
            DIVERSE_REPLAY_ONLY=True
            ONLINE_GATE_ENABLED=True
            SHADOW_FREQUENCY_DIAGNOSTIC=True
        fi
        if [[ -n "${ONLINE_GATE_OVERRIDE:-}" ]]; then
            ONLINE_GATE_ENABLED="${ONLINE_GATE_OVERRIDE}"
        fi
        if [[ "${VARIANT}" == "online_current" ]]; then
            REPLACEMENT_ENABLED=False
            STOP_WHEN_FULL=True
            ONLINE_UPDATE_STRATEGY=stop_when_full
        elif [[ "${VARIANT}" == "online_warmup" ]]; then
            REPLACEMENT_ENABLED=False
            STOP_WHEN_FULL=True
            ONLINE_UPDATE_STRATEGY=warmup_then_stop
        elif [[ "${VARIANT}" == "online_fifo_replace" ]]; then
            REPLACEMENT_ENABLED=True
            STOP_WHEN_FULL=False
            ONLINE_UPDATE_STRATEGY=fifo_replace
        elif [[ "${VARIANT}" == "online_similar_replace" ]]; then
            REPLACEMENT_ENABLED=True
            STOP_WHEN_FULL=False
            ONLINE_UPDATE_STRATEGY=most_similar_replace
        elif [[ "${VARIANT}" == online_warmup_replace_limit_* || "${VARIANT}" == online_warmup_value_alpha_* ]]; then
            REPLACEMENT_ENABLED=True
            STOP_WHEN_FULL=False
            ONLINE_UPDATE_STRATEGY=warmup_then_replace
        elif [[ "${VARIANT}" == "online_distill_raw" || "${VARIANT}" == "online_distill_only" || "${VARIANT}" == "online_distill_rebase" ]]; then
            REPLACEMENT_ENABLED=False
            STOP_WHEN_FULL=True
            ONLINE_UPDATE_STRATEGY=warmup_then_stop
        elif [[ "${VARIANT}" == "online_fixed" || "${VARIANT}" == "online_recent_only" || "${VARIANT}" == "online_recent_replay" || "${VARIANT}" == "online_joint_kv" || "${VARIANT}" == "online_oracle_diagnostic" || "${VARIANT}" == "online_representation_oracle" || "${VARIANT}" == "online_correction_query_alignment" || "${VARIANT}" == "online_observable_state_utility" || "${VARIANT}" == "online_temporal_correction_persistence" || "${VARIANT}" == "online_period_partial_selection" ]]; then
            REPLACEMENT_ENABLED=False
            STOP_WHEN_FULL=True
            ONLINE_UPDATE_STRATEGY=warmup_then_stop
            if [[ "${VARIANT}" == "online_recent_only" ]]; then
                ONLINE_VALUE_TRAINING=recent_only
            elif [[ "${VARIANT}" == "online_recent_replay" ]]; then
                ONLINE_VALUE_TRAINING=recent_replay
            elif [[ "${VARIANT}" == "online_joint_kv" ]]; then
                ONLINE_VALUE_TRAINING=joint_kv
            elif [[ "${VARIANT}" == "online_oracle_diagnostic" ]]; then
                ONLINE_VALUE_TRAINING=none
                ORACLE_MEMORY_DIAGNOSTIC=True
            elif [[ "${VARIANT}" == "online_representation_oracle" || "${VARIANT}" == "online_correction_query_alignment" ]]; then
                ONLINE_VALUE_TRAINING=none
                PROTOTYPE_REPRESENTATION_DIAGNOSTIC=True
            elif [[ "${VARIANT}" == "online_observable_state_utility" ]]; then
                ONLINE_VALUE_TRAINING=none
                OBSERVABLE_STATE_UTILITY_DIAGNOSTIC=True
            elif [[ "${VARIANT}" == "online_temporal_correction_persistence" ]]; then
                ONLINE_VALUE_TRAINING=none
                TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC=True
            elif [[ "${VARIANT}" == "online_period_partial_selection" ]]; then
                ONLINE_VALUE_TRAINING=none
                PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC=True
            else
                ONLINE_VALUE_TRAINING=none
            fi
        fi
        conda run --no-capture-output -n tstta python main.py \
            "${COMMON_ARGS[@]}" \
            TTA.METHOD TPA \
            TTA.DUAL.CALI_NAME TPAPrototypeAdapter \
            TTA.TPA.N_SOURCE "${N_SOURCE}" \
            TTA.TPA.N_ONLINE "${N_ONLINE}" \
            TTA.TPA.ANCHOR_CAPACITY 64 \
            TTA.TPA.DISTILL_MODE "${EFFECTIVE_DISTILL_MODE}" \
            TTA.TPA.LEGACY_VALUE_MODE "${LEGACY_VALUE_MODE}" \
            TTA.TPA.BANK_MODE "${BANK_MODE}" \
            TTA.TPA.REPLACEMENT_ENABLED "${REPLACEMENT_ENABLED}" \
            TTA.TPA.ONLINE_GATE_ENABLED "${ONLINE_GATE_ENABLED}" \
            TTA.TPA.DELAYED_ADMISSION_ENABLED "${DELAYED_ADMISSION_ENABLED}" \
            TTA.TPA.UNIFIED_RETRIEVAL_ENABLED "${UNIFIED_RETRIEVAL_ENABLED}" \
            TTA.TPA.HISTORICAL_REPLAY_ONLY "${HISTORICAL_REPLAY_ONLY}" \
            TTA.TPA.DIVERSE_REPLAY_ONLY "${DIVERSE_REPLAY_ONLY}" \
            TTA.TPA.STOP_WHEN_FULL "${STOP_WHEN_FULL}" \
            TTA.TPA.ONLINE_UPDATE_STRATEGY "${ONLINE_UPDATE_STRATEGY}" \
            TTA.TPA.ONLINE_WARMUP_BATCHES "${ONLINE_WARMUP_BATCHES}" \
            TTA.TPA.ONLINE_MAX_REPLACEMENTS "${ONLINE_MAX_REPLACEMENTS}" \
            TTA.TPA.ONLINE_VALUE_UPDATE_ALPHA "${ONLINE_VALUE_UPDATE_ALPHA}" \
            TTA.TPA.ONLINE_REPLACE_KEY "${ONLINE_REPLACE_KEY}" \
            TTA.TPA.ONLINE_VALUE_TRAINING "${ONLINE_VALUE_TRAINING}" \
            TTA.TPA.ORACLE_MEMORY_DIAGNOSTIC "${ORACLE_MEMORY_DIAGNOSTIC}" \
            TTA.TPA.PROTOTYPE_REPRESENTATION_DIAGNOSTIC "${PROTOTYPE_REPRESENTATION_DIAGNOSTIC}" \
            TTA.TPA.OBSERVABLE_STATE_UTILITY_DIAGNOSTIC "${OBSERVABLE_STATE_UTILITY_DIAGNOSTIC}" \
            TTA.TPA.TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC "${TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC}" \
            TTA.TPA.PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC "${PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC}" \
            TTA.TPA.PROTOTYPE_OPT_STEPS "${PROTOTYPE_OPT_STEPS}" \
            TTA.TPA.PROTOTYPE_OPT_LR "${PROTOTYPE_OPT_LR}" \
            TTA.TPA.SHADOW_FREQUENCY_DIAGNOSTIC "${SHADOW_FREQUENCY_DIAGNOSTIC}" \
            TTA.TPA.UTILITY_ROUTING_ENABLED "${UTILITY_ROUTING_ENABLED}" \
            TTA.TPA.UTILITY_ROUTING_CAPACITY "${UTILITY_ROUTING_CAPACITY}" \
            TTA.TPA.SOURCE_GATE_ENABLED "${SOURCE_GATE_ENABLED}" \
            TTA.TPA.STATIC_SOURCE_MODE "${STATIC_SOURCE_MODE}" \
            TTA.TPA.QUERY_DIAGNOSTIC_ENABLED "${QUERY_DIAGNOSTIC_ENABLED}" \
            RESULT_DIR "${RESULT_DIR}"
        ;;
    *)
        echo "Unknown variant: ${VARIANT}" >&2
        exit 2
        ;;
esac
