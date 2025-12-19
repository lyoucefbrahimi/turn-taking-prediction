#!/bin/bash
#SBATCH --job-name=eval-noatt-job-947
#SBATCH --partition=gpu              # Utilisation des GPU
#SBATCH --gres=gpu:3090:1           # Réserve 1 GPU 3090
#SBATCH --cpus-per-task=4            # Nombre de cœurs CPU alloués
#SBATCH --mem=16G                    # Mémoire allouée
#SBATCH --time=24:00:00              # Temps max du job (ex: 2h)
#SBATCH --output=logs/output_%j.log  # Fichier de log (avec ID du job)

echo "🔹 Chargement de l'environnement"
module load python/3.9 cuda/11.8  # Charge Python et CUDA adaptés

echo "🔹 Création et activation de l'environnement virtuel"
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

echo "🔹 Installation des dépendances"
pip install --upgrade pip setuptools wheel
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.1 \
  --force-reinstall --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cu118

pip install numpy==1.23.5 einops==0.7.0 pytorch-lightning pandas transformers -r requirements-train.txt

python -c "import pandas; print('✅ Pandas est bien installé')"

# Exécuter ton programme
srun python evaluation.py \
    --data_test_path /home/youcef.brahimi/Downloads/VAP-child-model-BERT/spred/train/data/data_vap_swb_test.csv \
    --vap_encoder_type cpc \
    --vap_cpc_model_pt /home/youcef.brahimi/Downloads/VAP-child-model-BERT/spred/asset/cpc/60k_epoch4-d0f474de.pt \
    --vap_freeze_encoder 1 \
    --vap_context_limit_cpc_sec -1 \
    --vap_frame_hz 50 \
    --event_frame_hz 50 \
    --data_batch_size 8 \
    --event_equal_hold_shift 0 \
    --devices 0 \
    --checkpoint /home/youcef.brahimi/VAP-child-model-NOATT/train/trained_data_0/

echo "✅ Fin du job"
