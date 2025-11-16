#!/bin/bash

#SBATCH --job-name=run
#SBATCH --time=0-00:15:00
#SBATCH --mem=15G
#SBATCH --partition=gpu
#SBATCH --constraint=gpu-80gb
#SBATCH --gpus=1
#SBATCH --output=/projects/parisahlab/alfa/projects/Hackathon2025/logs/out
#SBATCH --error=/projects/parisahlab/alfa/projects/Hackathon2025/logs/err
#SBATCH --account=parisahlab

/home/alfa/miniconda3/envs/hackathon2025/bin/python /projects/parisahlab/alfa/projects/Hackathon2025/model.py