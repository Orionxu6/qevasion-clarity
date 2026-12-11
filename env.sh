# Shared environment for all scripts (sourced, not executed).
export PATH="$HOME/.local/bin:$PATH"
# huggingface.co is not reachable from some networks; use the mirror unless overridden.
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
