# Use the official hub by default. Never send credentials to a third-party mirror.
export PATH="$HOME/.local/bin:$PATH"
export HF_ENDPOINT=https://huggingface.co
# On the pinned NumPy version, ties at the 100k TF-IDF cutoff can depend on sort dispatch.
# Match the training host. This affects only processes launched from the current shell.
if [[ "$(uname -m)" == x86_64 ]]; then
    export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES-X86_V4,AVX512_ICL,AVX512_SPR}"
fi
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
