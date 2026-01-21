#!/bin/sh -l

#SBATCH -A pur230012-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=0:10:00
#SBATCH --job-name=sam3d
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

if [ $# -lt 1 ]; then
    echo "Usage: sbatch sam3d_run.sh image_dir"
    exit 1
fi

INPUT_DIR=$1
WORKDIR=/anvil/projects/pur230012/sam3d

apptainer exec --nv \
    --bind $WORKDIR:/workspace \
    $WORKDIR/app/sam3d.sif \
    python3 /workspace/scripts/run_sam3d.py \
        --input-dir  /workspace/inputs/$INPUT_DIR \
        --output-dir /workspace/outputs/$INPUT_DIR
