#!/bin/bash
#SBATCH --job-name=train-swb-NOATT
#SBATCH --partition=gpu              # Utilisation des GPU
#SBATCH --gres=gpu:3090:2           # Réserve 1 GPU a100-10
#SBATCH --cpus-per-task=4            # Nombre de cœurs CPU alloués
#SBATCH --mem=16G                    # Mémoire allouée
#SBATCH --time=72:00:00              # Temps max du job (ex: 2h)
#SBATCH --output=logs/output_%j.log  # Fichier de log (avec ID du job)

echo "🔹 Chargement de l'environnement"
module load python/3.9 cuda/11.8  # Charge Python et CUDA adaptés

echo "🔹 Création et activation de l'environnement virtuel"

VENV_DIR="venv_$SLURM_JOB_ID"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

echo "🔹 Installation des dépendances"
pip install --upgrade pip setuptools wheel
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.1 \
  --force-reinstall --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cu118

pip install numpy==1.23.5 einops==0.7.0 pytorch-lightning pandas transformers -r requirements-train.txt

python -c "import pandas; print('✅ Pandas est bien installé')"

# Exécuter ton programme
srun python train.py \
    --data_train_path /home/youcef.brahimi/Downloads/VAP-child-model-BERT/spred/train/data/data_vap_swb_train.csv  \
    --data_val_path /home/youcef.brahimi/Downloads/VAP-child-model-BERT/spred/train/data/data_vap_swb_valid.csv  \
    --data_test_path /home/youcef.brahimi/Downloads/VAP-child-model-BERT/spred/train/data/data_vap_swb_test.csv \
    --vap_encoder_type cpc \
    --vap_cpc_model_pt /home/youcef.brahimi/VAP-child-model-NOATT/asset/cpc/60k_epoch4-d0f474de.pt \
    --vap_freeze_encoder 1 \
    --vap_context_limit -1 \
    --vap_context_limit_cpc_sec -1 \
    --vap_frame_hz 50 \
    --event_frame_hz 50 \
    --opt_early_stopping 0 \
    --opt_save_top_k 5 \
    --opt_max_epochs 25 \
    --opt_saved_dir /home/youcef.brahimi/VAP-child-model-NOATT/train/trained_data_248/ \
    --data_batch_size 8 \
    --data_num_workers 32 \
    --devices 0 \
    --seed 248

echo "✅ Fin du job"
