"""Intrinsic masked-language-model evaluation.

Masks one lowercase word per test sentence, asks the model to fill it back in
and reports two scores: how often the gold word is among the top-3 predictions
(score A) and how often it is the top-1 prediction (score B).  Supports the
projection-layer (``lwadapt``), adapter, continued-pretraining and LoRA
variants through ``--exp``.
"""

from paths import DATA_DIR, HF_CACHE_DIR, MODELS_DIR, RESULTS_DIR

from collections import defaultdict
import re
import transformers
# transformers.seed_everything(0)
dataset = defaultdict(dict)
# Older torch builds lack the dtype that recent transformers releases look
# up at import time; alias it so the import does not fail.
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    setattr(torch, "float8_e8m0fnu", torch.float32)
import torch
import numpy as np
from safetensors.torch import load_file
import os 
import random

import random
import re

random.seed(0)
def generate_outputs(text, model, tokenizer_):
    """Mask one lowercase word per sentence and collect the top-3 predictions.

    Returns the pipeline output, the gold words that were masked, and the
    masked sentences themselves.
    """
    inputs = []
    for num, line in enumerate(text):
        words_ind = []
        words = line.strip().split()
        for i, word in enumerate(words):
            if re.match("^[a-z]+", word) is not None:
                words_ind.append(i)
        a = random.sample(words_ind, k=1)[0]
        mask = words[a]
        words[a] = tokenizer_.mask_token
        inputs.append((" ".join(words), mask))

    mask_filler = transformers.pipeline("fill-mask", device="cuda", model=model, tokenizer=tokenizer_, tokenizer_kwargs= {"truncation":True, "max_length":512}, top_k=3, batch_size=32)
    outputs = mask_filler([line for line, mask in inputs], top_k=3, batch_size=4)
    return outputs, [mask for line, mask in inputs], inputs

def generate_score(model, tokenizer, mtokenizer, lng, tok="custom", ult=False):
    """Score A: gold word among the top 3.  Score B: gold word ranked first."""
    # model = transformers.BertForMaskedLM.from_pretrained(mdl_ckpt, ignore_mismatched_sizes=True)
    # # muse = transformers.BertForMaskedLM.from_pretrained(\"{MODELS_DIR}/baseline_False/non-align/muse/onlyGdFalse/2025-05-17_153718/checkpoint-463675/\", ignore_mismatched_sizes=True)\n",
    # # muse.bert.embeddings.word_embeddings = model.bert.embeddings.word_embeddings\n",
    # # muse.cls.predictions.decoder = model.cls.predictions.decoder\n",
    # # for i, lng in enumerate([\"br\", \"cy\", \"ga\", \"gd\"]):\n",
    # if not ult:
    tok_ = tokenizer[lng] if tok == "custom" else mtokenizer
    # else: 
    #     tok_ = mtokenizer
    # print(len(tok_))
    outputs, mask, inputs = generate_outputs(dataset["test"][lng]["text"][:5000], model.to('cuda'), tok_)
    score_a = sum([1 for seq, m in zip(outputs, mask) if m.strip() in [s["token_str"].strip() for s in seq]])/len(mask)
    score_b = sum([1 for seq, m in zip(outputs, mask) if m.strip() == seq[0]["token_str"].strip()])/len(mask)
    return score_a, score_b

import numpy as np

def create_mbertEmbeddings(mbert, mtokenizer, tokenizer):
    """Embed a custom vocabulary by averaging the base model's subword vectors."""
    print(tokenizer)
    print(len(tokenizer))
    res_emb = np.zeros((len(tokenizer), 768))
    for token, id in tokenizer.get_vocab().items():
        try: 
            res_emb[id] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        except:
            res_emb[id] = mbert.model.embeddings.tok_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
    return res_emb


def seed_everything(seed=42):
    """Seed every RNG in play and make cuDNN deterministic."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
import torch.nn as nn

class BertEmbeddingsCustom(nn.Module):
    """Construct the embeddings from word, position and token_type embeddings."""

    def __init__(self, config, adapter=False):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)

        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.relu = nn.GELU()
        # self.relu_1 = nn.GELU()
        # position_ids (1, len position emb) is contiguous in memory and exported when serialized
        # self.extra_projection_0 = nn.Linear(config.hidden_size, config.hidden_size,
        #                                   )  # Example: a linear layer that doesn't update during training

        # self.extra_projection_1 = nn.Linear(config.hidden_size, config.hidden_size,
        #                                   )  # Example: a linear layer that doesn't update during training

        if not adapter:
            self.extra_projection = nn.Linear(config.hidden_size, config.hidden_size,
                                            )  # Example: a linear layer that doesn't update during training
        else:
            self.extra_projection = NICECouplingBlock(dims_in=[[config.hidden_size]], 
                                            )

        self.register_buffer(
            "position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)), persistent=False
        )
        self.register_buffer(
            "token_type_ids", torch.zeros(self.position_ids.size(), dtype=torch.long), persistent=False
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        token_type_ids: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        past_key_values_length: int = 0,
    ) -> torch.Tensor:
        if input_ids is not None:
            input_shape = input_ids.size()
        else:
            input_shape = inputs_embeds.size()[:-1]
        
        residual = True
        relu = True
        
        batch_size, seq_length = input_shape

        if position_ids is None:
            position_ids = self.position_ids[:, past_key_values_length : seq_length + past_key_values_length]

        # Setting the token_type_ids to the registered buffer in constructor where it is all zeros, which usually occurs
        # when its auto-generated, registered buffer helps users when tracing the model without passing token_type_ids, solves
        # issue #5664
        if token_type_ids is None:
            if hasattr(self, "token_type_ids"):
                # NOTE: We assume either pos ids to have bsz == 1 (broadcastable) or bsz == effective bsz (input_shape[0])
                buffered_token_type_ids = self.token_type_ids.expand(position_ids.shape[0], -1)
                buffered_token_type_ids = torch.gather(buffered_token_type_ids, dim=1, index=position_ids)
                token_type_ids = buffered_token_type_ids.expand(batch_size, seq_length)
            else:
                token_type_ids = torch.zeros(input_shape, dtype=torch.long, device=self.position_ids.device)

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embeddings = inputs_embeds + token_type_embeddings

        position_embeddings = self.position_embeddings(position_ids)
        embeddings_0 = embeddings + position_embeddings
###########################################
        # embeddings = self.LayerNorm(embeddings_0)
        # embeddings_0 = self.dropout(embeddings)
###########################################
        embeddings = self.extra_projection(embeddings_0)
        
        if relu:
            embeddings = self.relu(embeddings)

        if residual:
            embeddings_1 = embeddings + embeddings_0

        else:
            embeddings_1 = embeddings
        embeddings = self.LayerNorm(embeddings_1)
        embeddings = self.dropout(embeddings)

        # embeddings_1 = self.extra_projection_0(embeddings_0)
        # embeddings_1 = self.relu(embeddings_1)
        # embeddings_1 = self.extra_projection_1(embeddings_1)
        # embeddings = embeddings_1 + embeddings_0
        # embeddings = self.LayerNorm(embeddings)
        # embeddings = self.dropout(embeddings)


        return embeddings



class ModernBertEmbeddingsCustom(nn.Module):
    """
    Same as BertEmbeddings with a tiny tweak for positional embeddings indexing.
    """

    def __init__(self, config, adapter=False):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.norm_eps, bias=config.norm_bias)
        self.dropout = nn.Dropout(config.embedding_dropout)
        self.relu = nn.GELU()
        self.extra_projection = nn.Linear(config.hidden_size, config.hidden_size,
                                            )  
        
    def forward(
        self, input_ids: torch.LongTensor | None = None, inputs_embeds: torch.Tensor | None = None
    ) -> torch.Tensor:
        if inputs_embeds is not None:

            hidden_states = inputs_embeds + self.relu(self.extra_projection((inputs_embeds)))
        else:
            hidden_states = self.tok_embeddings(input_ids) + self.relu(self.extra_projection(self.tok_embeddings(input_ids)))

        hidden_states = self.dropout(self.LayerNorm(hidden_states))


        return hidden_states

def init_data_tok(mname="mmbert", dsize_="5000", langs=["br", "cy", "ga", "gd", "en"]):
    """Load the base model, the per-language tokenizers and the evaluation data.

    Sentences shorter than nine words, without a lowercase word, or longer than
    the model's 512-token limit are skipped, since none of them can be scored.
    """
    tokenizer = defaultdict()
    if mname == "mbert":
        for lang in langs:
            tokenizer[lang] = transformers.PreTrainedTokenizerFast(tokenizer_file=f"{DATA_DIR}/tokens/{lang}.json")
            tokenizer[lang].pad_token = "[PAD]"
            tokenizer[lang].eos_token = "[PAD]"
            tokenizer[lang].sep_token = "[SEP]"
            tokenizer[lang].unk_token = "[UNK]"
            tokenizer[lang].cls_token = "[CLS]"
            tokenizer[lang].mask_token = "[MASK]"
            tokenizer[lang].model_max_length = 512
        mbert = transformers.BertForMaskedLM.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
        mtokenizer = transformers.AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased", cache_dir=HF_CACHE_DIR)
    else: 
        for lang in langs:
            tokenizer[lang] = transformers.AutoTokenizer.from_pretrained(f"{DATA_DIR}/tokenizer/jhu-clsp/mmBERT-base/mmBERT-base/{dsize_}/{lang}.json")
        mtokenizer = transformers.AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base", cache_dir=HF_CACHE_DIR)
        mbert = transformers.AutoModelForMaskedLM.from_pretrained("jhu-clsp/mmBERT-base", cache_dir=HF_CACHE_DIR)

    btokenizer = transformers.AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base", cache_dir=HF_CACHE_DIR)

    for lang in langs:
        for dsplit in ["train", "val", "test"]:
            dataset[dsplit][lang] = defaultdict(list)
            with open(f"{DATA_DIR}/mono/{lang}/{dsplit}") as file:
                i = 0
                for line in file:
                    max_exam = 5000 if dsplit == "train" else 5000
                    if len(line.split()) > 8 and i < max_exam:
                    # if len(line.split()) > 20 and i < max_exam:
                        if re.search(" [a-z]+", line.strip()) is not None and len(btokenizer.encode(line.strip())) < 512:
                            dataset[dsplit][lang]["text"].append(line)
                            dataset[dsplit][lang]["lang"].append(lang)
                            i += 1
                file.close()


    from datasets import Dataset
    d = defaultdict(dict)
    for lang in langs:
        for dsplit in ["train", "val", "test"]:
            d[lang][dsplit] = Dataset.from_dict(dataset[dsplit][lang])

    return mbert, tokenizer, mtokenizer, d

import argparse
parser = argparse.ArgumentParser()

parser.add_argument("--mname", default="mmbert", type=str, help="Path to the embedding file")
parser.add_argument("--lng", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--dsize", default=None, type=str, help="Path to the embedding file")
parser.add_argument("--mpath", default=None, type=str, help="Path to the model")
parser.add_argument("--exp", default=None, type=str, help="Experiment type")
parser.add_argument("--vocab", default=None, type=str, help="Experiment type")



def main(args: argparse.Namespace) -> None:
    import transformers
    if args.exp == "adapter":
        import adapters
    seed_everything(0)
    transformers.set_seed(0)

    def init_model(mname, mpath, exp):
        """Load the adapted checkpoint for the requested experiment type.

        lwadapt       projection-layer model: the custom embedding module has to
                      be rebuilt before the weights will load into it
        adapter       base model plus a saved language adapter
        cpt / lora    a plain checkpoint, LoRA weights already merged
        """
        if exp == "lwadapt":
            model_name = mpath
            model = transformers.AutoModelForMaskedLM.from_pretrained(model_name, ignore_mismatched_sizes=True)
            model.model.embeddings = ModernBertEmbeddingsCustom(model.model.config, adapter=False)
            mstate_dict = load_file(os.path.join(model_name, "model.safetensors"))
            model.load_state_dict(mstate_dict, strict=True)
            return model
        
        elif exp == "adapter":
            if args.vocab == "custom":
                model = transformers.AutoModelForMaskedLM.from_pretrained("jhu-clsp/mmbert-base", cache_dir=HF_CACHE_DIR, vocab_size=30000, ignore_mismatched_sizes=True)
                model.config.vocab_size = 30000
            else:
                model = transformers.AutoModelForMaskedLM.from_pretrained("jhu-clsp/mmbert-base", cache_dir=HF_CACHE_DIR)
            adapters.init(model)
            model.load_adapter(mpath, config="seq_bn_inv", load_as="lang_adapter", set_active=True)
            return model
        
        elif exp == "cpt" or exp == "lora":
            model = transformers.AutoModelForMaskedLM.from_pretrained(mpath, ignore_mismatched_sizes=True)
            return model
        
        else:
            raise ValueError(f"Unknown experiment type: {exp}")

    mname = "mmbert"
    dsize_ = args.dsize
    langs = ["qu", "ga", "gd"]


    import transformers
    from collections import defaultdict
    # Prepare the models and the tokenizers

    mbert, tokenizer, mtokenizer, d = init_data_tok(mname=mname, dsize_=dsize_, langs=langs)
    import torch
    import numpy as np
    from safetensors.torch import load_file
    import os 

    base = False
    proj_layer = True
    eval_pl = False

    
    for lng in [args.lng]:
        
        model = init_model(args.mname, args.mpath, args.exp)
        if args.vocab is None:
            tok_ = "custom" if args.exp =="lwadapt" else "mmbert"
        else:
            tok_ = args.vocab
        
        try:
            scorea, scoreb = generate_score(model, tokenizer, mtokenizer, lng, tok=tok_)
        except Exception as e:
            print(f"Error occurred while evaluating model: {e}")

    with open(f"{RESULTS_DIR}/eval_results_mlm_{args.exp}.txt", "a") as f:

        print(f"Model: {args.mpath} \n Score A: {scorea}, Score B: {scoreb}", file=f)

if __name__ == "__main__":
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args)

