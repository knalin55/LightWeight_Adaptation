"""Train a language-specific WordPiece tokenizer.

Takes an existing pretrained tokenizer and re-trains it from scratch on the
monolingual corpora of one or more languages, so that low-resource languages
get a vocabulary that is not dominated by the pretraining languages.

Example:
    python create_tokenizer.py --tokenizer_name_or_path jhu-clsp/mmBERT-base \
        --languages ga gd --vocab_size 30000 --dsize 50000
"""

from paths import DATA_DIR

from transformers import AutoTokenizer
import os
import random
from tokenizers import (
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
    Tokenizer,
)
from tokenizers.models import WordPiece

from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordPieceTrainer

import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--languages",
    nargs="+",
    help="Space-separated list of input wiki languages to train a shared tokenizer on",
    default=None,
)
parser.add_argument("--tokenizer_name_or_path", type=str, help="Pretrained tokenizer name or path")
parser.add_argument("--language", type=str, help="Single input wiki language (deprecated, use --languages)")
parser.add_argument("--vocab_size", type=int, default=30000, help="Vocabulary size for the tokenizer")
parser.add_argument(
    "--inputdir",
    type=str,
    default=f"{DATA_DIR}/mono",
    help="Root directory containing language subdirectories",
)
parser.add_argument(
    "--outputdir",
    type=str,
    default=f"{DATA_DIR}/tokens",
    help="Directory where the tokenizer JSON will be written",
)
parser.add_argument(
    "--dsize",
    type=int,
    default=50000,
    help="Size of the dataset to use for training",
)

def gather_language_files(inputdir: str, languages):
    """Return the training corpus of every requested language.

    Passing several languages trains one shared vocabulary over all of them.
    """
    files = []
    for language in languages:
        language_dir = os.path.join(inputdir, language)
        for split in ["train"]:
            path = os.path.join(language_dir, split)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Expected corpus file not found: {path}")
            files.append(path)
    return files


def main(args: argparse.Namespace) -> None:
    """Re-train a pretrained tokenizer on the given languages and save it."""

    from transformers import AutoTokenizer
    languages = args.languages if args.languages is not None else [args.language]

    # 1. Load an existing pretrained tokenizer
    old_tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path)

    # 2. Define a batch generator or iterator for your new training data
    def get_training_corpus(files, batch_size=1000):
        """Yield at most args.dsize lines across all corpus files."""
        i = 0
        for file in files:
            with open(file, "r") as f:
                for line in f:
                    i += 1
                    if i > args.dsize:
                        break
                    yield line.strip()
        # Or yield from a larger dataset:
        # for i in range(0, len(dataset), 1000):
        #     yield dataset[i : i + 1000]["text"]

    # 3. Retrain/adapt the tokenizer on the new corpus
    new_tokenizer = old_tokenizer.train_new_from_iterator(
        get_training_corpus(gather_language_files(args.inputdir, languages)), 
        vocab_size=args.vocab_size # Specify your desired vocabulary size
    )

    # 4. Save your new tokenizer
    # new_tokenizer.save_pretrained("./retrained-tokenizer")
    os.makedirs(args.outputdir, exist_ok=True)
    output_name = "_".join(languages)
    new_tokenizer.save_pretrained(os.path.join(args.outputdir, args.tokenizer_name_or_path.split("/")[-1], str(args.dsize), f"{output_name}.json"))


if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)