#!/usr/bin/env bash
# One-time downloads (run from the PROJECT folder, on a node with internet):
#  * FastText Common Crawl 300-d vectors for LogRobust (~1.5 GB zip, ~4.5 GB unzipped) -> assets/
#  * bert-base-uncased (NeuralLog) and distilbert-base-nli-mean-tokens (LogFormer) into the HF cache
set -euo pipefail
PY=${PY:-/storage/home/roqaya/conda_envs/AD/bin/python}
mkdir -p assets
if [ ! -f assets/crawl-300d-2M.vec ]; then
  wget -c https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip -O assets/crawl-300d-2M.vec.zip
  unzip -o assets/crawl-300d-2M.vec.zip -d assets && rm assets/crawl-300d-2M.vec.zip
fi
$PY - <<'PY'
from transformers import AutoModel, AutoTokenizer
AutoTokenizer.from_pretrained("bert-base-uncased"); AutoModel.from_pretrained("bert-base-uncased")
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/distilbert-base-nli-mean-tokens")
print("models cached")
PY
