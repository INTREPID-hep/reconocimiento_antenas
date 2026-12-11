#!/bin/bash
# Sweep of ConvNeXt distillation variants (one after another, 1 GPU). Leaves sweep_summary.txt with the result.
#
# To start when the main distillation finishes (NUMBER = the one sbatch gave):
#   sbatch -p momafastgpu --gres=gpu:rtx4090:1 --cpus-per-task=4 --mem=32G --time=06:00:00 \
#          --dependency=afterok:NUMBER --export=ALL,CORES=4,WORKERS=4,EPOCHS=15 sweep_cnx.sh
#
# Each variant uses its folder embed_cnx_<name>/ and its log sweep_<name>.log.
# They are compared by val; the TEST with the vector quantized to 1/16 is the one that counts for the DPU.

cd "$(dirname "$0")" || exit 1
source ~/ft_env/bin/activate || exit 1

export OMP_NUM_THREADS=${CORES:-4}
EPOCHS=${EPOCHS:-15}
COMMON="--teacher models/train_convnext_small_3/best.pt --data images --epochs $EPOCHS --workers ${WORKERS:-4}"

run() {   # run <name> <extra arguments...>
    name=$1; shift
    echo "=== $name: $* ($(date))" | tee -a sweep_summary.txt
    python -u distill_convnext.py $COMMON --out "embed_cnx_$name" "$@" > "sweep_$name.log" 2>&1
    grep -E "best epoch|Similarity per stage|TEST with the vector quantized" "sweep_$name.log" | tee -a sweep_summary.txt
    echo "" | tee -a sweep_summary.txt
}

run no_feat --feat-weight 0
run emb256   --emb 256 --hid 128
run lr3e4    --lr 3e-4

echo "=== sweep finished ($(date))" | tee -a sweep_summary.txt
