import logging
import os
import math
import copy
import torch
from dataclasses import dataclass, field
from transformers import RobertaForMaskedLM, RobertaTokenizerFast, DataCollatorForLanguageModeling, AdamW, RobertaTokenizer
from transformers import TrainingArguments, HfArgumentParser
from transformers import LongformerModel, RobertaModel
from transformers.models.longformer.modeling_longformer import LongformerSelfAttention
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import lightning as pl
from typing import List, Dict, Any
import ast
from lightning.pytorch.loggers import WandbLogger
from argparse import ArgumentParser
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

class RobertaLongSelfAttention(LongformerSelfAttention):
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        attention_mask = attention_mask.squeeze(dim=2).squeeze(dim=1)
        is_index_masked = attention_mask < 0
        is_index_global_attn = attention_mask > 0
        #is_global_attn = any(is_index_global_attn.flatten())
        is_global_attn = is_index_global_attn.flatten().any().item()
        return super().forward(hidden_states,
                               is_index_masked=is_index_masked,
                               is_index_global_attn=is_index_global_attn,
                               is_global_attn=is_global_attn,
                               attention_mask=attention_mask,
                               output_attentions=output_attentions)


class RobertaLongForMaskedLM(RobertaForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        for i, layer in enumerate(self.roberta.encoder.layer):
            # replace the `modeling_bert.BertSelfAttention` object with `LongformerSelfAttention`
            layer.attention.self = RobertaLongSelfAttention(config, layer_id=i)

def create_long_model(save_model_to, attention_window, max_pos):
    model = RobertaForMaskedLM.from_pretrained(down_load_path)
    tokenizer = RobertaTokenizer.from_pretrained(down_load_path, model_max_length=max_pos)
    config = model.config

    tokenizer.model_max_length = max_pos
    tokenizer.init_kwargs['model_max_length'] = max_pos
    with open("opcode.txt", 'r') as f:
        lines = [line.strip() for line in f]
        new_tokens = list(set(lines))
    tokenizer.add_tokens(new_tokens)

    current_max_pos, embed_size = model.roberta.embeddings.position_embeddings.weight.shape
    max_pos += 2  # NOTE: RoBERTa has positions 0,1 reserved, so embedding size is max position + 2
    config.max_position_embeddings = max_pos
    assert max_pos > current_max_pos
    new_pos_embed = model.roberta.embeddings.position_embeddings.weight.new_empty(max_pos, embed_size)
    k = 2
    step = current_max_pos - 2
    while k < max_pos - 1:
        new_pos_embed[k:(k + step)] = model.roberta.embeddings.position_embeddings.weight[2:]
        k += step
    model.roberta.embeddings.position_embeddings.weight.data = new_pos_embed
    model.roberta.embeddings.position_ids.data = torch.tensor([i for i in range(max_pos)]).reshape(1, max_pos)

    config.attention_window = [attention_window] * config.num_hidden_layers
    for i, layer in enumerate(model.roberta.encoder.layer):
        longformer_self_attn = LongformerSelfAttention(config, layer_id=i)
        longformer_self_attn.query = layer.attention.self.query
        longformer_self_attn.key = layer.attention.self.key
        longformer_self_attn.value = layer.attention.self.value

        longformer_self_attn.query_global = copy.deepcopy(layer.attention.self.query)
        longformer_self_attn.key_global = copy.deepcopy(layer.attention.self.key)
        longformer_self_attn.value_global = copy.deepcopy(layer.attention.self.value)

        layer.attention.self = longformer_self_attn

    model.resize_token_embeddings(len(tokenizer))
    model.save_pretrained(save_model_to)
    tokenizer.save_pretrained(save_model_to)
    return model, tokenizer

def copy_proj_layers(model):
    for i, layer in enumerate(model.roberta.encoder.layer):
        layer.attention.self.query_global = copy.deepcopy(layer.attention.self.query)
        layer.attention.self.key_global = copy.deepcopy(layer.attention.self.key)
        layer.attention.self.value_global = copy.deepcopy(layer.attention.self.value)
    return model

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.texts = texts
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        encoding["attention_mask"][0][0] = 2
        # print("encoding:***********************:", encoding)
        return {
            "input_ids": encoding["input_ids"].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

class BertMLMDataModule(pl.LightningDataModule):
    def __init__(
            self,
            train_texts: List[str],
            tokenizer: RobertaTokenizer,
            train_batch_size: int = 2,
            valid_batch_size: int = 8,
            max_length: int = 128,
            mlm_probability: float = 0.15
    ):
        super().__init__()
        self.train_texts = train_texts
        self.tokenizer = tokenizer
        self.train_batch_size = train_batch_size
        self.valid_batch_size = valid_batch_size
        self.max_length = max_length
        self.mlm_probability = mlm_probability
        self.data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=True,
            mlm_probability=self.mlm_probability
        )

    def setup(self, stage: str = None):
        self.train_dataset = TextDataset(
            texts=self.train_texts[:len(self.train_texts)-1000],
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
        self.valid_dataset = TextDataset(
            texts=self.train_texts[-1000:],
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            collate_fn=self.data_collator,
            shuffle=True,
            num_workers=2,
            persistent_workers=True
        )

    def val_dataloader(self):  # GPU加num_workers
        return DataLoader(
            self.valid_dataset,
            batch_size=self.valid_batch_size,
            collate_fn=self.data_collator,
            shuffle=False,
            num_workers=2,
            persistent_workers=True
        )

class BertForMLM(pl.LightningModule):
    def __init__(
            self, save_path: str = './pretrained_roberta',
            model_name: str = 'roberta-base',
            learning_rate: float = 2e-5,
            weight_decay: float = 0.01
    ):
        super().__init__()

        self.save_hyperparameters()

        self.tokenizer = RobertaTokenizer.from_pretrained(model_path)
        self.save_path = save_path
        self.model = RobertaLongForMaskedLM.from_pretrained(model_path)
        self.epoch_j = 0

    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

    def training_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels']
        )
        loss = outputs.loss
        self.log('train_loss_step', loss, prog_bar=True, reduce_fx="mean")
        return loss

    def on_train_end(self):
        self.model.save_pretrained(self.save_path)

    def on_train_epoch_end(self):
        self.model.save_pretrained(f"{save_path_epoch}/epoch_{self.epoch_j}")

        self.tokenizer.save_pretrained(f"{save_path_epoch}/epoch_{self.epoch_j}")
        self.epoch_j = self.epoch_j + 1

    def validation_step(self, batch, batch_idx):
        outputs = self(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels']
        )
        loss = outputs.loss
        self.log('valid_loss_step', loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "weight_decay": 0.01
            },
            {
                "params": [p for n, p in self.model.named_parameters()
                           if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0
            }
        ]

        optimizer = optim.AdamW(optimizer_grouped_parameters, lr=2e-5, eps=1e-6)

        return optimizer

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure):
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.parameters(), 5.0)

        # 学习率warmup
        if self.trainer.global_step < 100000:
            lr_scale = min(1.0, float(self.trainer.global_step + 1) / 100000)
            for pg in optimizer.param_groups:
                pg['lr'] = lr_scale * 2e-5

        optimizer.step(closure=optimizer_closure)

if __name__ == '__main__':
    argparser = ArgumentParser()
    argparser.add_argument('--attention_window', type=int, help='512', default=512)
    argparser.add_argument('--max_pos', type=int, help='4096', default=4096)
    argparser.add_argument('--train_batch_size', type=int, help='2', default=4)
    argparser.add_argument('--valid_batch_size', type=int, help='8', default=8)
    argparser.add_argument('--device', type=str, help='[2]', default='[2]')
    argparser.add_argument('--max_steps', type=int, help='600000', default=300000)
    argparser.add_argument('--max_epochs', type=int, help='5', default=5)
    argparser.add_argument('--logging_steps', type=int, help='100', default=50)
    argparser.add_argument('--val_check_interval', type=int, help='100', default=10000)
    argparser.add_argument('--accumulate_grad_batches', type=int, help='32', default=16)
    argparser.add_argument('--zhiding', type=str, help='any', default="20w")
    argparser.add_argument('--path_list_number', type=int, help='2', default=2)
    args1 = argparser.parse_args()

    down_load_path = "./saved_models_download/roberta-base"
    model_path = f'save_Model_Init_Gai_Optim/All_500_Add_Token_roberta-base-{args1.attention_window}-{args1.max_pos}_{args1.zhiding}'
    if not os.path.exists(model_path):
        os.makedirs(model_path)

    model, tokenizer = create_long_model(
        save_model_to=model_path, attention_window=args1.attention_window, max_pos=args1.max_pos)

    print("model.config:", model.config)
    print("tokenizer.model_max_length:", tokenizer.model_max_length)

    path_list = ["archive_first_04-29", "archive_first_05-01", "archive_first_05-02", "archive_first_05-05",
                 "archive_second_04-29", "archive_second_05-01", "archive_second_05-02"]

    save_path = f'./save_Model_Gai_Optim/All_500_Add_Token_roberta-base-{args1.attention_window}-{args1.max_pos}_{args1.zhiding}_{args1.train_batch_size}'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    save_path_epoch = f'./save_Model_Gai_Optim/All_500_Add_Token_roberta-base-{args1.attention_window}-{args1.max_pos}_{args1.zhiding}_epoch_{args1.train_batch_size}'
    for index_epoch in range(0, 5):
        if not os.path.exists(f"{save_path_epoch}/epoch_{index_epoch}"):
            os.makedirs(f"{save_path_epoch}/epoch_{index_epoch}")

    texts1 = []
    for path_i in path_list[:args1.path_list_number]:
        with open(f"./text_list_BFS_SEP/{path_i}.txt", "r") as file:
            content = file.read()
            now_text_list = ast.literal_eval(content)
        texts1.extend(now_text_list)

    data_module = BertMLMDataModule(
        train_texts=texts1,
        tokenizer=tokenizer,
        train_batch_size=args1.train_batch_size,
        valid_batch_size=args1.valid_batch_size,
        max_length=tokenizer.model_max_length,
        mlm_probability=0.15
    )

    model_1 = BertForMLM(save_path=save_path)

    device_list = ast.literal_eval(args1.device)

    # 训练
    trainer = pl.Trainer(
        max_epochs=args1.max_epochs,
        devices= device_list,
        val_check_interval= args1.val_check_interval,
        log_every_n_steps=args1.logging_steps,
        accumulate_grad_batches=args1.accumulate_grad_batches,
    )
    trainer.fit(model_1, data_module)
