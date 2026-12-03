##  Installation

### Requirements

- Python ≥ 3.9 (tested on 3.10)
- PyTorch≥ 2.0 (CPU or CUDA)
- Optional: CUDA ≥ 11.8 for GPU training (recommended for the 200-epoch 5-fold KIPAN run)

### pip (recommended)

bash
# 1. Clone
git clone https://github.com/<your-username>/mma-kan.git
cd mma-kan

# 2. (Optional but recommended) create a virtual env
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
