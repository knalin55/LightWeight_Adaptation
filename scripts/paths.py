"""Central definition of every filesystem path used by these experiments.

No user-specific absolute path is hard-coded anywhere in the code base: each
root below is read from an environment variable and falls back to a directory
next to this file.  To run the scripts on a new machine, export the roots you
need, e.g.

    export PROJECT_ROOT=/scratch/lightwt_adapt
    export DATA_DIR=$PROJECT_ROOT/data
    export HF_CACHE_DIR=$PROJECT_ROOT/.cache

The expected layout under ``DATA_DIR`` is::

    mono/<lang>/{train,val,test}          monolingual corpora, one sentence per line
    parallel/<src>-<tgt>/<lang>           sentence-aligned corpora
    tokenizer/<model>/<model>/<dsize>/    tokenizers trained by create_tokenizer.py
    tokens/<lang>.json                    older single-file tokenizers
    ftEmbed/<lang>/ft_align.npy           aligned fastText matrices
    mbert_emb/embeddings_<lang>.npy       mBERT-derived embedding matrices
    ga_ud/, gd_ud/                        Universal Dependencies treebanks
"""

import os

# Root of the whole experiment tree; everything else defaults to a subdirectory.
PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.dirname(os.path.abspath(__file__))
)

# Corpora, tokenizers, treebanks and pre-computed embedding matrices.
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))

# Embedding matrices used by utils.create_embeddings.
EMBED_DIR = os.environ.get("EMBED_DIR", os.path.join(DATA_DIR, "embeddings"))

# Hugging Face download cache (shared by every from_pretrained call).
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", os.path.join(PROJECT_ROOT, ".cache"))

# Trainer output: intermediate checkpoints, logs and metrics of a running job.
RUNS_DIR = os.environ.get("RUNS_DIR", os.path.join(PROJECT_ROOT, "runs"))

# Final models that are kept once a run has finished.
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(PROJECT_ROOT, "models"))

# Plain-text score files written by the eval_* scripts.
RESULTS_DIR = os.environ.get("RESULTS_DIR", os.path.join(PROJECT_ROOT, "results"))

# Scratch space for the fine-tuning runs performed during evaluation; the
# eval scripts delete their subdirectory again when they are done.
EVAL_LOG_DIR = os.environ.get("EVAL_LOG_DIR", os.path.join(PROJECT_ROOT, "eval_results"))

# MUSE cross-lingual word vectors (only used by the legacy GPT-2 utilities).
MUSE_DIR = os.environ.get("MUSE_DIR", os.path.join(DATA_DIR, "muse"))
