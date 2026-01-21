#!/bin/sh -l

#SBATCH -A pur230012-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=0:05:00
#SBATCH --job-name=sam3d-test

export WORKDIR=/anvil/projects/pur230012/sam3d

apptainer exec --nv \
    --bind $WORKDIR:/workspace \
    $WORKDIR/app/sam3d.sif \
    python3 /workspace/scripts/test.py
