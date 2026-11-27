"""Legacy shared helpers kept for the training scripts that still import them.

Same functionality as utils.py (metrics, embedding matrices, freezing) but with
the original, more permissive behaviour.  Prefer utils.py for new code.
"""

from paths import PROJECT_ROOT, DATA_DIR, MUSE_DIR

import numpy as np
from collections import defaultdict
import torch


import sklearn
import evaluate
import numpy as np
metric = evaluate.load("accuracy")

import sklearn
import evaluate
import numpy as np
import transformers

# from transformers import BertModel, BertConfig
import torch.nn as nn

# class CustomBertEmbeddings(nn.Module):
#     def __init__(self, config):
#         super().__init__()
#         # Load the original embeddings
#         self.original_embeddings = transformers.BertModel(config).embeddings
        
#         # Add your new layer here
#         self.extra_projection = nn.Linear(config.hidden_size, config.hidden_size)

#     def forward(self, input_ids=None, token_type_ids=None, position_ids=None):
#         # 1. Run original embedding pass
#         hidden_states = self.original_embeddings(
#             input_ids=input_ids, token_type_ids=token_type_ids, position_ids=position_ids
#         )
#         # 2. Add layer logic
#         hidden_states = self.extra_projection(hidden_states)
#         return hidden_states


metric = evaluate.load("accuracy", device="cpu")

def compute_metrics(eval_pred):
    """Accuracy over the masked positions only (label -100 marks "ignore")."""
    predictions, labels = eval_pred
    # predictions = np.argmax(logits, axis=-1)
    indices = [[i for i, x in enumerate(labels[row]) if x != -100] for row in range(len(labels))]

    labels = [labels[row][indices[row]] for row in range(len(labels))]
    labels = [item for sublist in labels for item in sublist]

    predictions = [predictions[0][row][indices[row]] for row in range(len(predictions[0]))]
    predictions = [item for sublist in predictions for item in sublist]
    results = metric.compute(predictions=predictions, references=labels)
    results["eval_accuracy"] = results["accuracy"]
    results.pop("accuracy")
    return results

# def compute_metrics(eval_preds):
#     print(eval_preds)
#     preds, labels = eval_preds
#     # preds have the same shape as the labels, after the argmax(-1) has been calculated
#     # by preprocess_logits_for_metrics
#     labels = labels.reshape(-1)
#     preds = preds[0].reshape(-1)
#     mask = labels != -100
#     labels = labels[mask]
#     preds = preds[mask]
#     return metric.compute(predictions=preds, references=labels)

def preprocess_logits_for_metrics(logits, labels):
    """
    Original Trainer may have a memory leak. 
    This is a workaround to avoid storing too many tensors that are not needed.
    """
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels

def load_vector(path):
    """Read a text embedding file (word followed by floats) into a matrix."""
    with open(path) as file:
        ga_emb = np.zeros((30000,768))
        for i, line in enumerate(file):
            if i == 0:
                pass
            else:
                word, vect = line.rstrip().split(' ', 1)
                vect = np.fromstring(vect, sep=' ')
                # if np.linalg.norm(vect) == 0:  # avoid to have null embeddings
                #     vect[0] = 0.01
                ga_emb[i-1] = vect
    return ga_emb     

def create_mbertEmbeddings(**args):
    """Embed every token of a custom vocabulary with the base model.

    A token of the new vocabulary is usually several subwords for the base
    tokenizer, so its vector is the mean of those subword vectors.  The two
    branches cover the BERT and the ModernBERT module layouts.
    """
    print(args["tokenizer"])
    print(len(args["tokenizer"]))
    res_emb = np.zeros((len(args["tokenizer"]), 768))
    for token, id in args["tokenizer"].get_vocab().items():
        try: 
            res_emb[id] = args["mbert"].bert.embeddings.word_embeddings(args["mtokenizer"](token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        except:
            res_emb[id] = args["mbert"].model.embeddings.tok_embeddings(args["mtokenizer"](token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
    return res_emb

def create_randomEmbeddings(**args):
    """Uniform random embedding matrix, used as the no-transfer baseline."""
    print(args["tokenizer"])
    print(len(args["tokenizer"]))
    res_emb = np.random.uniform(size=(len(args["tokenizer"]), 768), low=-1, high=1)
    # for token, id in args["tokenizer"].get_vocab().items():
    #     res_emb[id] = args["mbert"].bert.embeddings.word_embeddings(args["mtokenizer"](token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
    return res_emb

def create_embeddings(emb_type, vocab, lngs, tokenizer, mtokenizer, mbert, avg=False, model_name="mbert", mbertft_dsize=None):
    """Build the embedding matrix for the requested vocabulary/source pair.

    vocab:    custom (one 30k block per language) / mbert (the model's own) / mix
    emb_type: mbert / fasttext / muse / muse_swapped / isovec / random
    avg:      average the chosen vectors with the base model's own vectors
    """

    if vocab != "model_vocab" and vocab is not None:
        n_lngs = len(lngs)
        res_emb = np.zeros((30000*n_lngs, 768))
        mbert_emb = np.zeros((30000*n_lngs, 768))
    else:
        if model_name == "mmbert":
            res_emb = mbert.model.embeddings.tok_embeddings.weight.cpu().detach().numpy()
        else:
            res_emb = mbert.bert.embeddings.word_embeddings.weight.cpu().detach().numpy()

    print(tokenizer[lngs[0]])

    if vocab == "custom" or vocab == "mix":
        embed_path = defaultdict(dict)
        for lng in lngs:
            embed_path["fasttext"][lng] = [np.load, f"{DATA_DIR}/ftEmbed/{lng}/ft_align.npy"]
            if mbertft_dsize is not None:
                embed_path["mbert_ft"][lng] = [np.load, f"{DATA_DIR}/mbert_emb/embeddings_{lng}_{mbertft_dsize}.npy"]
            else:
                embed_path["mbert_ft"][lng] = [np.load, f"{DATA_DIR}/mbert_emb/embeddings_{lng}.npy"]
            # embed_path["isovec"][lng] = [np.load, f"{DATA_DIR}/isovec/{lng}/embed.npy"]
            embed_path["model_embed"][lng] = [create_mbertEmbeddings, {"mbert":mbert, "mtokenizer":mtokenizer, "tokenizer":tokenizer[lng]}]
            embed_path["random"][lng] = [create_randomEmbeddings, {"mbert":mbert, "mtokenizer":mtokenizer, "tokenizer":tokenizer[lng]}]
    
        # embed_path["muse"]["br"] = [load_vector, f"{MUSE_DIR}/3j375s07uy/vectors-br.txt"]
        # embed_path["muse"]["cy"] = [load_vector, f"{MUSE_DIR}/pq1kqseezd/vectors-cy.txt"]
        # embed_path["muse"]["ga"] = [load_vector, f"{DATA_DIR}/ga.emb"]
        # embed_path["muse"]["gd"] = [load_vector, f"{MUSE_DIR}/q5jjo3us4g/vectors-gd.txt"]
        
        # embed_path["muse_swapped"]["br"] = [np.load, f"{PROJECT_ROOT}/ga-br.npy"]
        # embed_path["muse_swapped"]["cy"] = [np.load, f"{PROJECT_ROOT}/ga-cy.npy"]
        # embed_path["muse_swapped"]["ga"] = [load_vector, f"{DATA_DIR}/ga.emb"]
        # embed_path["muse_swapped"]["gd"] = [np.load, f"{PROJECT_ROOT}/ga-gd.npy"]

    else:
        embed_path = defaultdict(dict)
        for lng in lngs:

            # embed_path["fasttext"][lng] = [np.loadtxt, f"{DATA_DIR}/{model_name}_{lng}/embed.npy"]
            embed_path["model_embed"][lng] = [create_mbertEmbeddings, {"mbert":mbert, "mtokenizer":mtokenizer, "tokenizer":tokenizer[lng]}]
            embed_path["random"][lng] = [create_randomEmbeddings, {"mbert":mbert, "mtokenizer":mtokenizer, "tokenizer":tokenizer[lng]}]
            # embed_path["isovec"][lng]  = lambda x: np.load(f"") # fix this
            # embed_path["muse"][lng]  = lambda x: load_vector(f"") # fix this
            # embed_path["muse_swapped"][lng]  = lambda x: f"" # fix this


    if vocab == "custom":
        if emb_type == "mbert" or emb_type == "bert" or emb_type == "mmbert" or emb_type == "xlm" or emb_type == "roberta" or emb_type == "random" or emb_type == "model_embed":
            res_emb = np.concatenate([embed_path[emb_type][lng][0](**embed_path[emb_type][lng][1]) for lng in lngs], axis=0)
        else:
            try:
                res_emb = np.concatenate([embed_path[emb_type][lng][0](embed_path[emb_type][lng][1]) for lng in lngs], axis=0)
            except:
                res_emb = np.concatenate([np.loadtxt(embed_path[emb_type][lng][1]) for lng in lngs], axis=0)
    elif vocab == "mix":
        res_emb = embed_path["model_embed"][lngs[0]][0](**embed_path["model_embed"][lngs[0]][1])

    else:
        if emb_type == "model_embed" or emb_type == "random":
            res_emb = np.concatenate([embed_path[emb_type][lng][0](**embed_path[emb_type][lng][1]) for lng in lngs], axis=0)

        else:
            res_emb = embed_path[emb_type][lngs[0]] # fix this

    print(res_emb.shape)
    # Overwrite the special tokens with the base model vectors and, if asked,
    # collect those vectors for the averaging step below.
    for i, lng in enumerate(lngs):
        for token, id in tokenizer[lng].get_vocab().items():
            id_ = len(tokenizer[lng])*i + id
            if token in mtokenizer.all_special_tokens:
                try: 
                    res_emb[id_] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
                except:
                    res_emb[id_] = mbert.model.embeddings.tok_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        
            if avg: mbert_emb[id_] = mbert.bert.embeddings.word_embeddings(mtokenizer(token, return_tensors="pt")['input_ids'])[0][1:-1].mean(axis=0).detach().numpy()
        if res_emb.shape[0] == tokenizer[lng].vocab_size:
            break
    if avg:
        res_emb = (res_emb + mbert_emb)/2

    return res_emb


def freeze_emb(model, embedding=None, train="full", model_name="mbert"):
    """Install a new embedding matrix and decide which parameters are trained.

    train: full (everything) / partial (body only) / inverse (embeddings only).
    The three branches only differ in where the embedding and the output
    projection live in the respective model class.
    """
    print(model_name)
    print(embedding.shape)
    if model_name == "mbert" or model_name == "bert" or model_name == "random":
        model.bert.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embedding.shape[0], embedding_dim=768, _weight=torch.from_numpy(embedding).to(dtype=torch.float32))
        model.config.vocab_size = embedding.shape[0]
        model.cls.predictions.decoder = torch.nn.Linear(in_features=768, out_features=embedding.shape[0], bias = True)
        model.cls.predictions.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embedding))

        for params in model.parameters():
            params.requires_grad = train == "full" or train == "partial" 

        train_ = train == "full" or train == "inverse"
        model.bert.embeddings.word_embeddings.weight.requires_grad = train_
        model.cls.predictions.decoder.weight.requires_grad = train_
        print(embedding.shape)
    elif model_name == "mmbert":
        model.model.embeddings.tok_embeddings = torch.nn.Embedding(num_embeddings=embedding.shape[0], embedding_dim=768, _weight=torch.from_numpy(embedding).to(dtype=torch.float32))
        model.config.vocab_size = embedding.shape[0]
        model.decoder = torch.nn.Linear(in_features=768, out_features=embedding.shape[0], bias = True)
        model.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embedding))

        for params in model.parameters():
            params.requires_grad = train == "full" or train == "partial" 

        train_ = train == "full" or train == "inverse"
        model.model.embeddings.tok_embeddings.weight.requires_grad = train_
        model.decoder.weight.requires_grad = train_
        print(embedding.shape)
    else:

        model.roberta.embeddings.word_embeddings = torch.nn.Embedding(num_embeddings=embedding.shape[0], embedding_dim=768, _weight=torch.from_numpy(embedding).to(dtype=torch.float32))
        model.config.vocab_size = embedding.shape[0]
        model.lm_head.decoder = torch.nn.Linear(in_features=768, out_features=embedding.shape[0], bias = True)
        model.lm_head.decoder.weight = torch.nn.Parameter(torch.FloatTensor(embedding))

        for params in model.parameters():
            params.requires_grad = train == "full" or train == "partial" 

        train_ = train == "full" or train == "inverse"
        model.roberta.embeddings.word_embeddings.weight.requires_grad = train_
        model.lm_head.decoder.weight.requires_grad = train_
        print(embedding.shape)

    return model
