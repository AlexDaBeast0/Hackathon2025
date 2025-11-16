#!/bin/bash

#SBATCH --job-name=hackathon_train
#SBATCH --time=0-12:00:00
#SBATCH --mem=15G
#SBATCH --partition=gpu
#SBATCH --constraint=gpu-80gb
#SBATCH --gpus=1
#SBATCH --output=/projects/parisahlab/alfa/logs/out.txt
#SBATCH --error=/projects/parisahlab/alfa/logs/err.txt
#SBATCH --account=parisahlab


/home/alfa/miniconda3/envs/hackathon2025/bin/python /projects/parisahlab/alfa/projects/Hackathon2025/model.py
