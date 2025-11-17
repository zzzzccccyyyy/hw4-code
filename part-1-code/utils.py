import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import re

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    # Design and implement the transformation as mentioned in pdf
    # You are free to implement any transformation but the comments at the top roughly describe
    # how you could implement two of them --- synonym replacement and typos.

    # You should update example["text"] using your transformation

    def apply_typo(word, max_changes = 1):
        QWERTY_NEIGHBORS = {
            "q":["w","a"], "w":["q","e","s"], "e":["w","r","d"], "r":["e","t","f"], "t":["r","y","g"],
            "y":["t","u","h"], "u":["y","i","j"], "i":["u","o","k"], "o":["i","p","l"], "p":["o"],
            "a":["q","s","z"], "s":["a","w","d","x"], "d":["s","e","f","c"], "f":["d","r","g","v"],
            "g":["f","t","h","b"], "h":["g","y","j","n"], "j":["h","u","k","m"], "k":["j","i","l"],
            "l":["k","o"],
            "z":["a","x"], "x":["z","s","c"], "c":["x","d","v"], "v":["c","f","b"], "b":["v","g","n"],
            "n":["b","h","m"], "m":["n","j"]
        }
        if len(word) < 4 or not any(ch.isalpha() for ch in word):
            return word
        w_list = list(word)

        idxs = [i for i, ch in enumerate(w_list) if ch.lower() in QWERTY_NEIGHBORS]
        if not idxs:
            return word
        for _ in range(max_changes):
            i = random.choice(idxs)
            ch = w_list[i]
            neigh = QWERTY_NEIGHBORS.get(ch.lower(), [])
            if not neigh:
                continue
            repl = random.choice(neigh)

            w_list[i] = repl.upper() if ch.isupper() else repl
        new_word= "".join(w_list)
        return new_word

    def sample_synonym(word, pos=None):
        synsets = wordnet.synsets(word, pos=pos) if pos else wordnet.synsets(word)
        if not synsets:
            return None
        cands = set()
        lw = word.lower()
        for s in synsets:
            for lemma in s.lemmas():
                name = lemma.name().replace("_", " ")
                if name.lower() != lw and name.isalpha():
                    cands.add(name)
        if not cands:
            return None
        return random.choice(list(cands))
    

    text = example["text"]
    if not text or not isinstance(text, str):
        return example
    p_syn  = 0.15  
    p_typo = 0.23
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)

    idx_words = [i for i, t in enumerate(tokens) if re.fullmatch(r"\w+", t)]
    pos_by_idx = {}

    try:
        from nltk import pos_tag  
        tagged = pos_tag([tokens[i] for i in idx_words])
        for (tok, tag), idx in zip(tagged, idx_words):
            pos_by_idx[idx] = tag
    except Exception:
        pos_by_idx = {}  

    for i in idx_words:
        w = tokens[i]
        if len(w) < 4 or w.isdigit():
            continue

        r = random.random()
        replaced = False

        if r < p_syn:
            pos_tag= pos_by_idx.get(i, "")
            if pos_tag.startswith("N"): 
               wn_pos= wordnet.NOUN
            elif pos_tag.startswith("V"): 
                wn_pos= wordnet.VERB
            elif pos_tag.startswith("J"):
                wn_pos= wordnet.ADJ
            elif pos_tag.startswith("R"): 
                wn_pos= wordnet.ADV
            else:
                wn_pos= None
            syn = sample_synonym(w, pos=wn_pos)
            if syn:
                if w.isupper():
                    syn = syn.upper()
                elif len(w) > 1 and w[0].isupper():
                    syn = syn.capitalize()
                tokens[i] = syn
                replaced = True


        if not replaced and r < p_syn + p_typo:
            typo = apply_typo(w, max_changes=1)
            if typo != w:
                tokens[i] = typo
    out = []
    no_space_before = set(".,!?;:%)]}'”")
    no_space_after  = set("([{'“")
    for t in tokens:
        if not out:
            out.append(t)
            continue
        if t in no_space_before or out[-1] in no_space_after:
            out[-1] = out[-1] + t
        else:
            out.append(" " + t)
    text = "".join(out)
    example["text"] = text

    ##### YOUR CODE ENDS HERE ######

    return example
