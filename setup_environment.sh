#!/bin/bash
set -e

echo "Setting up environment for Arabic ASR/AST Benchmarking..."

# Install system dependencies
# Note: ffmpeg is crucial for audio processing
if ! command -v ffmpeg &> /dev/null; then
    echo "ffmpeg not found, please install it (e.g., sudo apt update && sudo apt install ffmpeg)"
fi

# Install Python requirements
pip install -r requirements.txt

# Verify CUDA
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); if torch.cuda.is_available(): print(f'GPU: {torch.cuda.get_device_name(0)}')"

echo "Environment setup complete."
