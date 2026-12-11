#!/bin/bash
# ConvNeXt-S (BN/ReLU) distillation on CPU. Meant to be sent to the job queue.
#
#   CORES=32 bash run_distill_cnx.sh                 # direct run (CPU)
#   CORES=32 RESUME=1 bash run_distill_cnx.sh        # resume an interrupted job
#
# Slurm, CPU (slow: hours):
#   sbatch -p batch --cpus-per-task=16 --mem=40G --time=16:00:00 --export=ALL,CORES=16 run_distill_cnx.sh
# Slurm, GPU (RTX 4090 of the momafastgpu partition; with a GPU AMP is used and the data loading becomes the bottleneck):
#   sbatch -p momafastgpu --gres=gpu:rtx4090:1 --cpus-per-task=4 --mem=32G --time=02:00:00 --export=ALL,CORES=4,WORKERS=4 run_distill_cnx.sh
# If your queue reserves memory: training at batch 32 can reach ~25-30 GB (estimate). If it fails
# for lack of memory, use BATCH=16.

CORES=${CORES:-16}
EPOCHS=${EPOCHS:-12}
BATCH=${BATCH:-32}
WORKERS=${WORKERS:-2}

cd "$(dirname "$0")" || exit 1
source ~/ft_env/bin/activate || exit 1

# threads = requested cores (otherwise PyTorch uses those of the whole machine)
export OMP_NUM_THREADS=$CORES
export MKL_NUM_THREADS=$CORES

echo "start: $(date)  cores=$CORES workers=$WORKERS epochs=$EPOCHS batch=$BATCH resume=${RESUME:-0}"
python -u distill_convnext.py \
    --teacher models/train_convnext_small_3/best.pt \
    --data images --out embed_cnx \
    --epochs "$EPOCHS" --batch "$BATCH" --workers "$WORKERS" \
    ${RESUME:+--resume} >> distill_cnx.log 2>&1
echo "end: $(date)  code=$?"
