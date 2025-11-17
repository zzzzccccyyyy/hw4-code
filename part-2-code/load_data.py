import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        assert split in ["train", "dev", "test"]
        self.data_folder = data_folder
        self.split = split

        # T5 tokenizer
        self.tokenizer = T5TokenizerFast.from_pretrained("google-t5/t5-small", use_fast=True)
        # Use an extra-id token as BOS for the decoder
        # self.bos_id = self.tokenizer.convert_tokens_to_ids("<extra_id_0>")
        self.bos_id = self.tokenizer.pad_token_id
        self.eos_id = self.tokenizer.eos_token_id

        # Containers for tokenized data
        self.encoder_ids = []          # List[Tensor], each [T_enc]
        self.decoder_inputs = []       # List[Tensor], each [T_dec] (train/dev only)
        self.decoder_targets = []      # List[Tensor], each [T_dec] (train/dev only)

        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        train_x, train_y, dev_x, dev_y, test_x = load_prompting_data(data_folder)

        if split == "train":
            x_list = train_x
            y_list = train_y
        elif split == "dev":
            x_list = dev_x
            y_list = dev_y
        else:  # "test"
            x_list = test_x
            y_list = None  # no ground-truth SQL for test

        for i, src in enumerate(x_list):
            src = f"Translate English to SQL: {src}"
            enc_ids = tokenizer(
                src,
                add_special_tokens=True,   
                truncation=True
            ).input_ids
            self.encoder_ids.append(torch.tensor(enc_ids, dtype=torch.long))

            if y_list is not None:
                tgt = y_list[i]

                tgt_ids = tokenizer(
                    tgt,
                    add_special_tokens=False,
                    truncation=True
                ).input_ids

                # Decoder input: [BOS] + y_0 ... y_{T-1}
                dec_in = [self.bos_id] + tgt_ids
                # Decoder target: y_0 ... y_{T-1} + [EOS]
                dec_tgt = tgt_ids + [self.eos_id]

                self.decoder_inputs.append(torch.tensor(dec_in, dtype=torch.long))
                self.decoder_targets.append(torch.tensor(dec_tgt, dtype=torch.long))

        self.n_examples = len(self.encoder_ids)

    
    def __len__(self):
        return self.n_examples

    def __getitem__(self, idx):
        enc = self.encoder_ids[idx]

        # Initial decoder input (first token) is always BOS token
        init_dec = torch.tensor([self.bos_id], dtype=torch.long)

        if self.split == "test":
            return enc, init_dec
        else:
            dec_in = self.decoder_inputs[idx]
            dec_tgt = self.decoder_targets[idx]
            return enc, dec_in, dec_tgt, init_dec

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Returns: To be compatible with the provided training loop, you should be returning
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * decoder_inputs: Decoder input ids of shape BxT' to be fed into T5 decoder.
        * decoder_targets: The target tokens with which to train the decoder (the tokens following each decoder input)
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids_list, decoder_in_list, decoder_tgt_list, init_dec_list = zip(*batch)


    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    decoder_inputs = pad_sequence(decoder_in_list, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_tgt_list, batch_first=True, padding_value=PAD_IDX)

    initial_decoder_inputs = pad_sequence(init_dec_list, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.

    Inputs:
        * batch (List[Any]): batch is a list of length batch_size, where each index contains what
                             the dataset __getitem__ function returns.

    Recommended returns: 
        * encoder_ids: The input ids of shape BxT to be fed into the T5 encoder.
        * encoder_mask: Mask of shape BxT associated with padding tokens in the encoder input
        * initial_decoder_inputs: The very first input token to be decoder (only to be used in evaluation)
    '''
    encoder_ids_list, init_dec_list = zip(*batch)

    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()

    initial_decoder_inputs = pad_sequence(init_dec_list, batch_first=True, padding_value=PAD_IDX)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, "train.nl"))
    train_y = load_lines(os.path.join(data_folder, "train.sql"))
    dev_x   = load_lines(os.path.join(data_folder, "dev.nl"))
    dev_y   = load_lines(os.path.join(data_folder, "dev.sql"))
    test_x  = load_lines(os.path.join(data_folder, "test.nl"))


    assert len(train_x) == len(train_y), "train.txt and train.sql length mismatch"
    assert len(dev_x) == len(dev_y), "dev.txt and dev.sql length mismatch"

    return train_x, train_y, dev_x, dev_y, test_x