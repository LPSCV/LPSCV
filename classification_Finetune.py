import logging
import os
import math
import copy
import torch
from dataclasses import dataclass, field
from transformers import RobertaForMaskedLM, DataCollatorForLanguageModeling, AdamW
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
import torch.nn as nn
import torchmetrics
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
import random
from typing import Tuple, List
from transformers.optimization import (
    Adafactor,
    get_cosine_schedule_with_warmup,
    get_cosine_with_hard_restarts_schedule_with_warmup,
    get_linear_schedule_with_warmup,
    get_polynomial_decay_schedule_with_warmup,
)
from transformers import RobertaTokenizer, AdamW

import random
from typing import List, Tuple, Any
import numpy as np

import numpy as np


def average_nested_lists_numpy(nested_list):
    arr = np.array(nested_list, dtype=float)
    return arr.mean(axis=0).tolist()


def balanced_sampling(names: List[Any], labels_split: List[int], pos_neg_ratio: float = 1 / 3) -> Tuple[List[Any], List[int]]:
    positive_samples = [name for name, label in zip(names, labels_split) if label == 1]
    negative_samples = [name for name, label in zip(names, labels_split) if label == 0]
    n_positive = len(positive_samples)
    n_negative = len(negative_samples)

    if pos_neg_ratio >= 1:
        desired_negative = min(n_negative, int(n_positive / pos_neg_ratio))
        desired_positive = min(n_positive, int(desired_negative * pos_neg_ratio))
    else:
        desired_positive = min(n_positive, int(n_negative * pos_neg_ratio))
        desired_negative = min(n_negative, int(desired_positive / pos_neg_ratio))

    desired_positive = max(1, desired_positive)
    desired_negative = max(1, desired_negative)

    sampled_positive = random.sample(positive_samples, desired_positive)
    sampled_negative = random.sample(negative_samples, desired_negative)

    sampled_names = sampled_positive + sampled_negative
    sampled_labels = [1] * len(sampled_positive) + [0] * len(sampled_negative)

    combined = list(zip(sampled_names, sampled_labels))
    random.shuffle(combined)
    sampled_names, sampled_labels = zip(*combined)

    return list(sampled_names), list(sampled_labels)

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
            layer.attention.self = RobertaLongSelfAttention(config, layer_id=i)

def create_long_model(save_model_to, attention_window, max_pos):
    model = RobertaForMaskedLM.from_pretrained('roberta-base')
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base', model_max_length=max_pos)
    config = model.config

    tokenizer.model_max_length = max_pos
    tokenizer.init_kwargs['model_max_length'] = max_pos
    with open("opcode.txt", 'r') as f:
        lines = [line.strip() for line in f]
        new_tokens = list(set(lines))
    tokenizer.add_tokens(new_tokens)

    current_max_pos, embed_size = model.roberta.embeddings.position_embeddings.weight.shape
    max_pos += 2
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


def split_data_by_label(
        names: List[str],
        labels: List[int],
        num_samples_per_class: int = 50
):
    combined = list(zip(names, labels))
    random.shuffle(combined)
    names_shuffled, labels_shuffled = zip(*combined)
    names_shuffled, labels_shuffled = list(names_shuffled), list(labels_shuffled)

    label1_indices = [i for i, label in enumerate(labels_shuffled) if label == 1]
    label0_indices = [i for i, label in enumerate(labels_shuffled) if label == 0]

    sampled_label1_split_train_valid = label1_indices[:30]
    sampled_label0_split_train_valid = label0_indices[:30]

    sampled_label1 = sampled_label1_split_train_valid[: num_samples_per_class]
    sampled_label0 = sampled_label0_split_train_valid[: num_samples_per_class]
    sampled_names_label1 = [names_shuffled[i] for i in sampled_label1]
    sampled_names_label0 = [names_shuffled[i] for i in sampled_label0]

    sampled_label1_valid = sampled_label1_split_train_valid[num_samples_per_class: num_samples_per_class+num_samples_per_class // args1.div]# random.sample(list(sampled_label1_split_train_valid_remain), num_samples_per_class // args1.div)
    sampled_label0_valid = sampled_label0_split_train_valid[num_samples_per_class: num_samples_per_class+num_samples_per_class // args1.div]# random.sample(list(sampled_label0_split_train_valid_remain), num_samples_per_class // args1.div)

    valid_names_label1 = [names_shuffled[i] for i in sampled_label1_valid]
    valid_names_label0 = [names_shuffled[i] for i in sampled_label0_valid]

    all_sampled_indices = set(sampled_label1_split_train_valid + sampled_label0_split_train_valid)
    remaining_names = [name for i, name in enumerate(names_shuffled) if i not in all_sampled_indices]
    remaining_labels = [label for i, label in enumerate(labels_shuffled) if i not in all_sampled_indices]


    return sampled_names_label1, sampled_names_label0, valid_names_label1, valid_names_label0, remaining_names, remaining_labels

def generate_texts_labels(label1_samples, label0_samples, valid_names_samples_label1, valid_names_samples_label0, remaining_names_samples, remaining_labels_samples):

    all_names = label1_samples + label0_samples + valid_names_samples_label1 + valid_names_samples_label0 + remaining_names_samples
    texts_vul = []
    for name_i in all_names:
        with open(f"./Data_Preprocess/{args1.name}/byte_runtime_filie_opcode_BFS_SEP/{args1.vul}/{name_i}.txt", 'r') as f1:
            lines = f1.readlines()
        texts_vul.append(lines[0].strip())
    labels_list = [1] * args1.shot + [0] * args1.shot + [1]* len(valid_names_samples_label1) + [0]*len(valid_names_samples_label0) + remaining_labels_samples
    labels_tensor = torch.tensor(labels_list)
    return texts_vul, labels_tensor


def generate_texts_labels_test(test_names_samples, test_labels_samples):
    texts_vul = []
    for name_i in test_names_samples:
        with open(f"./Data_Preprocess/{args1.name}/byte_runtime_filie_opcode_BFS_SEP/{args1.vul}/{name_i}.txt", 'r') as f1:
            lines = f1.readlines()
        texts_vul.append(lines[0].strip())
    labels_tensor = torch.tensor(test_labels_samples)
    return texts_vul, labels_tensor


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.texts = texts
        self.max_length = max_length
        self.labels = labels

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
        return {
            "input_ids": encoding["input_ids"].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }, self.labels[idx]

class BertMLMDataModule(pl.LightningDataModule):
    def __init__(
            self,
            train_texts: List[str],
            labels,
            tokenizer: RobertaTokenizer,
            train_batch_size: int = 2,
            valid_batch_size: int = 8,
            max_length: int = 128,
    ):
        super().__init__()
        self.train_texts = train_texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.train_batch_size = train_batch_size
        self.valid_batch_size = valid_batch_size
        self.max_length = max_length

    def setup(self, stage: str = None):

        self.train_dataset = TextDataset(
            texts=self.train_texts[:args1.shot * 2],
            labels=self.labels[:args1.shot * 2],
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )

        self.valid_dataset = TextDataset(
            texts=self.train_texts[args1.shot * 2 : args1.shot * 2 + 2*(args1.shot // args1.div)],
            labels=self.labels[args1.shot * 2 : args1.shot * 2 + 2*(args1.shot // args1.div)],
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )

        self.test_dataset = TextDataset(
            texts=self.train_texts[args1.shot * 2 + 2 * (args1.shot // args1.div):],
            labels=self.labels[args1.shot * 2 + 2 * (args1.shot // args1.div):],
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )


    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=2,
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.valid_batch_size,
            shuffle=False,
            num_workers=2,
            persistent_workers=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.valid_batch_size,
            shuffle=False,
            num_workers=2,
            persistent_workers=True
        )

class Test_DataModule(pl.LightningDataModule):
    def __init__(
            self,
            test_texts: List[str],
            test_labels,
            tokenizer: RobertaTokenizer,
            train_batch_size: int = 2,
            test_batch_size: int = 8,
            max_length: int = 128,
            # mlm_probability: float = 0.15
    ):
        super().__init__()
        self.test_texts = test_texts
        self.labels = test_labels
        self.tokenizer = tokenizer
        self.test_batch_size = test_batch_size
        self.max_length = max_length

    def setup(self, stage: str = None):
        self.test_dataset = TextDataset(
            texts=self.test_texts,
            labels=self.labels,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=2,
            persistent_workers=True
        )

def write_metrics_to_txt(file_path, metrics, average_metric_list, average_path):
    average_path_final = f"{txt_path_bili_i}/{bili_i}_average_final.txt"
    if bili_stage:
        with open(file_path, 'a') as f:
            for key, value in metrics.items():
                if key == "test_acc, test_f1, test_recall, test_precision":
                    value_1 = ','.join(value)
                    line = f"{value_1}\n"
                    f.write(line)

        if test_i == args1.test_i - 1:
            average_result = average_nested_lists_numpy(average_metric_list)
            average_result_final.append(average_result)
            value_1 = str(average_result)
            value_2 = value_1[1:-1]
            with open(average_path, 'a') as f:
                line = f"{value_2}\n"
                f.write(line)

        if test_i == args1.test_i - 1 and train_num == args1.train_num - 1:
            average_result_final_1 = average_nested_lists_numpy(average_result_final)
            value_1 = str(average_result_final_1)
            value_2 = value_1[1:-1]
            with open(average_path_final, 'a') as f:
                line = f"{value_2}\n"
                f.write(line)

    else:
        with open(file_path, 'a') as f:

            for key, value in metrics.items():
                if key == "test_acc, test_f1, test_recall, test_precision":
                    value_1 = ','.join(value)
                    line = f"{value_1}\n"
                    f.write(line)

        if train_num == args1.train_num - 1:
            average_result = average_nested_lists_numpy(average_metric_list)
            value_1 = str(average_result)
            value_2 = value_1[1:-1]
            with open(average_path, 'a') as f:
                line = f"{value_2}\n"
                f.write(line)

class longBertForClassification(pl.LightningModule):
    def __init__(
            self, save_path: str = './pretrained_roberta',
            model_name: str = 'roberta-base',
            learning_rate: float = 2e-5,
            weight_decay: float = 0.01
    ):
        super().__init__()

        self.save_hyperparameters()

        self.tokenizer = RobertaTokenizer.from_pretrained(tokenizer_path)
        self.save_path = save_path
        self.model = RobertaLongForMaskedLM.from_pretrained(model_path)

        if args1.dong_layer == 0:
            for param in self.model.parameters():
                param.requires_grad = False
        elif args1.dong_layer == -1:
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.roberta.encoder.layer[-1].parameters():
                param.requires_grad = True
        else:
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.roberta.encoder.layer[-1].parameters():
                param.requires_grad = True
            for param in self.model.roberta.encoder.layer[-2].parameters():
                param.requires_grad = True

        self.mlp = nn.Sequential(
            nn.Linear(768, 768),
            nn.GELU(),
            nn.Dropout(args1.dropout),
            nn.LayerNorm(768),
            nn.Linear(768, 2)
        )

        self.train_acc = torchmetrics.Accuracy(task='binary')
        self.train_f1 = torchmetrics.F1Score(task='binary')
        self.train_precision = torchmetrics.Precision(task='binary')
        self.train_recall = torchmetrics.Recall(task='binary')

        self.valid_acc = torchmetrics.Accuracy(task='binary')
        self.valid_f1 = torchmetrics.F1Score(task='binary')
        self.valid_precision = torchmetrics.Precision(task='binary')
        self.valid_recall = torchmetrics.Recall(task='binary')

        self.test_acc = torchmetrics.Accuracy(task='binary')
        self.test_f1 = torchmetrics.F1Score(task='binary')
        self.test_precision = torchmetrics.Precision(task='binary')
        self.test_recall = torchmetrics.Recall(task='binary')

        self.train_step_loss = []
        self.valid_step_loss = []
        self.test_step_loss = []
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, input_ids, attention_mask):
        output_1 = self.model.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask, output_hidden_states=True
        )
        cls_embeddings = output_1.last_hidden_state[:, 0, :]

        output_2 = self.mlp(cls_embeddings)

        return output_2

    def training_step(self, batch, batch_idx):
        batch_1, targets = batch
        targets_label = targets.to(torch.int64)

        outputs = self(
            input_ids=batch_1['input_ids'],
            attention_mask=batch_1['attention_mask']
        )

        loss = self.criterion(outputs, targets_label)
        self.log("train_loss_step", loss, prog_bar=True, reduce_fx="mean")

        pre_label = torch.argmax(outputs, dim=1)

        self.train_step_loss.append(loss)
        self.train_acc.update(pre_label, targets_label)
        self.train_f1.update(pre_label, targets_label)
        self.train_precision.update(pre_label, targets_label)
        self.train_recall.update(pre_label, targets_label)
        return loss

    def on_train_epoch_end(self):
        train_avg_loss = torch.stack(self.train_step_loss).mean()

        self.log('train_avg_loss_epoch', train_avg_loss)
        self.log('train_acc_epoch', self.train_acc.compute())
        self.log('train_f1_epoch', self.train_f1.compute())
        self.log('train_precision_epoch', self.train_precision.compute())
        self.log('train_recall_epoch', self.train_recall.compute())

        self.train_step_loss = []
        self.train_acc.reset()
        self.train_f1.reset()
        self.train_precision.reset()
        self.train_recall.reset()

    def validation_step(self, batch, batch_idx):
        batch_1, targets = batch
        targets_label = targets.to(torch.int64)

        outputs = self(
            input_ids=batch_1['input_ids'],
            attention_mask=batch_1['attention_mask']
        )

        loss = self.criterion(outputs, targets_label)
        self.log("val_loss_step", loss, prog_bar=True, reduce_fx="mean")

        pre_label = torch.argmax(outputs, dim=1)

        self.valid_step_loss.append(loss)
        self.valid_acc.update(pre_label, targets_label)
        self.valid_f1.update(pre_label, targets_label)
        self.valid_precision.update(pre_label, targets_label)
        self.valid_recall.update(pre_label, targets_label)

    def on_validation_epoch_end(self):
        valid_avg_loss = torch.stack(self.valid_step_loss).mean()

        self.log('valid_avg_loss_epoch', valid_avg_loss)
        self.log('valid_acc_epoch', self.valid_acc.compute())
        self.log('valid_f1_epoch', self.valid_f1.compute())
        self.log('valid_precision_epoch', self.valid_precision.compute())
        self.log('valid_recall_epoch', self.valid_recall.compute())

        self.valid_step_loss = []
        self.valid_acc.reset()
        self.valid_f1.reset()
        self.valid_precision.reset()
        self.valid_recall.reset()

    def test_step(self, batch, batch_idx):
        batch_1, targets = batch
        targets_label = targets.to(torch.int64)

        outputs = self(
            input_ids=batch_1['input_ids'],
            attention_mask=batch_1['attention_mask']
        )

        loss = self.criterion(outputs, targets_label)

        pre_label = torch.argmax(outputs, dim=1)

        self.test_step_loss.append(loss)
        self.test_acc.update(pre_label, targets_label)
        self.test_f1.update(pre_label, targets_label)
        self.test_precision.update(pre_label, targets_label)
        self.test_recall.update(pre_label, targets_label)

    def on_test_epoch_end(self):
        test_avg_loss = torch.stack(self.test_step_loss).mean()

        self.log('test_avg_loss', test_avg_loss)
        self.log('test_acc', self.test_acc.compute())
        self.log('test_f1', self.test_f1.compute())
        self.log('test_precision', self.test_precision.compute())
        self.log('test_recall', self.test_recall.compute())

        if bili_stage:
            metrics_file = f"{txt_path_bili_i}/{bili_i}.txt"
            metrics_file_average = f"{txt_path_bili_i}/{bili_i}_average.txt"

            # 第一次写入
            T_loss = str(test_avg_loss)
            T_acc = str(self.test_acc.compute())
            T_f1 = str(self.test_f1.compute())
            T_recall = str(self.test_recall.compute())
            T_pre = str(self.test_precision.compute())
            metrics1 = {
                "vul": f"{args1.vul}",
                "test_avg_loss": T_loss.split('(')[1].split(',')[0],
                "test_acc, test_f1, test_recall, test_precision": [T_acc.split('(')[1].split(',')[0], T_f1.split('(')[1].split(',')[0],
                                                                   T_recall.split('(')[1].split(',')[0], T_pre.split('(')[1].split(',')[0]],

            }
            average_metric_list_bili.append([T_acc.split('(')[1].split(',')[0], T_f1.split('(')[1].split(',')[0],
                                    T_recall.split('(')[1].split(',')[0], T_pre.split('(')[1].split(',')[0]])
            write_metrics_to_txt(metrics_file, metrics1, average_metric_list_bili, metrics_file_average)
        else:
            metrics_file_1 = f"{txt_path}/result.txt"
            metrics_file_average_1 = f"{txt_path}/result_average.txt"

            T_loss = str(test_avg_loss)
            T_acc = str(self.test_acc.compute())
            T_f1 = str(self.test_f1.compute())
            T_recall = str(self.test_recall.compute())
            T_pre = str(self.test_precision.compute())
            metrics1 = {
                "vul": f"{args1.vul}",
                "test_avg_loss": T_loss.split('(')[1].split(',')[0],
                "test_acc, test_f1, test_recall, test_precision": [T_acc.split('(')[1].split(',')[0],
                                                                   T_f1.split('(')[1].split(',')[0],
                                                                   T_recall.split('(')[1].split(',')[0],
                                                                   T_pre.split('(')[1].split(',')[0]],

            }
            average_metric_list_model.append([T_acc.split('(')[1].split(',')[0], T_f1.split('(')[1].split(',')[0],
                                        T_recall.split('(')[1].split(',')[0], T_pre.split('(')[1].split(',')[0]])
            write_metrics_to_txt(metrics_file_1, metrics1, average_metric_list_model, metrics_file_average_1)

        self.test_step_loss = []
        self.test_acc.reset()
        self.test_f1.reset()
        self.test_precision.reset()
        self.test_recall.reset()

    def configure_optimizers(self):
        no_decay = ["bias", "LayerNorm.weight"]

        # 分类头参数分组
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in self.model.roberta.encoder.layer[-1].named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "lr": 2e-5,
                "weight_decay": 0.01
            },
            {
                "params": [p for n, p in self.model.roberta.encoder.layer[-1].named_parameters()
                           if any(nd in n for nd in no_decay)],
                "lr": 2e-5,
                "weight_decay": 0.0
            },
            {
                "params": [p for n, p in self.mlp.named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "lr": 5e-5,
                "weight_decay": 0.01
            },
            {
                "params": [p for n, p in self.mlp.named_parameters()
                           if any(nd in n for nd in no_decay)],
                "lr": 5e-5,
                "weight_decay": 0.0
            }
        ]
        return optim.AdamW(optimizer_grouped_parameters, eps=1e-8)


if __name__ == '__main__':
    argparser = ArgumentParser()  # 定义一个获取命令行参数类的实例，可以根据实际情况增加
    argparser.add_argument('--attention_window', type=int, help='512', default=512)
    argparser.add_argument('--max_pos', type=int, help='4096', default=4096)
    argparser.add_argument('--train_batch_size', type=int, help='2', default=2)
    argparser.add_argument('--valid_batch_size', type=int, help='8', default=4)
    argparser.add_argument('--test_batch_size', type=int, help='8', default=4)
    argparser.add_argument('--device', type=str, help='[2]', default='[3]')
    argparser.add_argument('--max_steps', type=int, help='600000', default=300000)
    argparser.add_argument('--logging_steps', type=int, help='100', default=2)
    argparser.add_argument('--val_check_interval', type=int, help='100', default=2)
    argparser.add_argument('--epoch', type=int, help='50 100 200', default=20)
    argparser.add_argument('--epoch_i', type=int, help='50 100 200', default=4)
    argparser.add_argument('--vul', type=str, help='access_control', default='access_control')
    argparser.add_argument('--shot', type=int, help='50', default=20)
    argparser.add_argument("--adafactor", action="store_true")
    argparser.add_argument('--accumulate_grad_batches', type=int, help='32', default=2)
    argparser.add_argument('--lr', type=float, help='32', default=0.00005)
    argparser.add_argument('--dropout', type=float, help='32', default=0.2)
    argparser.add_argument('--name', type=str, help='32', default="ge-sc")
    argparser.add_argument('--size', type=int, help='2', default=2)
    argparser.add_argument('--dong_layer', type=int, help='-1', default=-1)
    argparser.add_argument('--train_num', type=int, help='-1', default=10)
    argparser.add_argument('--test_i', type=int, help='-1', default=5)
    argparser.add_argument('--div', type=int, help='-1', default=2)
    argparser.add_argument('--clip', type=float, help='-1', default=0.5)
    args1 = argparser.parse_args()

    average_metric_list_model = []
    average_result_final = []
    for train_num in range(args1.train_num):

        check_path = f'./XIN-chongpao_youxian_finetuing_model_BFS_SEP_Shot_Dong_BiLi-PART-ALL-9-3_Gai_clip_{args1.clip}/Gai_batch_{args1.test_batch_size}-{args1.train_batch_size}_{args1.accumulate_grad_batches}_checkpoints_{args1.name}_Gai_Optim_size_{args1.size}_Dong_{args1.dong_layer}_{args1.shot}/{args1.vul}/{args1.max_pos}-{train_num}-Dong_{args1.dong_layer}_{args1.shot}_div_{args1.div}_{args1.clip}'
        print("check_path", check_path)
        if not os.path.exists(check_path):
            os.makedirs(check_path)

        txt_path = f"XIN-chongpao_youxian-MAIN_Gai_{args1.test_batch_size}-train_{args1.train_batch_size}_leiji_{args1.accumulate_grad_batches}_clip_{args1.clip}/Dong_{args1.dong_layer}_{args1.shot}_div_{args1.div}/{args1.vul}_{args1.max_pos}"
        if not os.path.exists(f"{txt_path}"):
            os.makedirs(f"{txt_path}")

        device_list = ast.literal_eval(args1.device)

        tokenizer_path = f'./save_Model_Gai_Optim/All_500_Add_Token_roberta-base-{args1.attention_window}-{args1.max_pos}_20w_epoch_{args1.size}/epoch_{args1.epoch_i}'
        print("#####################:tokenizer_path", tokenizer_path)

        model_path = f'./save_Model_Gai_Optim/All_500_Add_Token_roberta-base-{args1.attention_window}-{args1.max_pos}_20w_epoch_{args1.size}/epoch_{args1.epoch_i}'

        print("#####################:model_path", model_path)
        if args1.name == "ge-sc":
            with open(f"./Data_Preprocess/{args1.name}/dot_label_quchong/{args1.vul}/dot_name.txt", 'r') as f:
                evm_lines = [line.strip() for line in f]
        else:
            with open(f"./Data_Preprocess/{args1.name}/dot_label_quchong/{args1.vul}/dot_name.txt", 'r') as f:
                evm_lines = [line.strip() for line in f]
            for index_ele in range(len(evm_lines)):
                evm_lines[index_ele] = evm_lines[index_ele].split(".")[0]

        with open(f"./Data_Preprocess/{args1.name}/dot_label_quchong/{args1.vul}/dot_label.txt", 'r') as f:
            label_lines = [int(line.strip()) for line in f]

        label1_samples_wai, label0_samples_wai, valid_names_samples_label1_wai, valid_names_samples_label0_wai, remaining_names_samples_wai, remaining_labels_samples_wai = split_data_by_label(evm_lines, label_lines, args1.shot)

        texts_wai, labels_wai = generate_texts_labels(label1_samples_wai, label0_samples_wai, valid_names_samples_label1_wai, valid_names_samples_label0_wai, remaining_names_samples_wai, remaining_labels_samples_wai)

        tokenizer = RobertaTokenizer.from_pretrained(tokenizer_path)
        data_module = BertMLMDataModule(
            train_texts=texts_wai,
            labels=labels_wai,
            tokenizer=tokenizer,
            train_batch_size=args1.train_batch_size,
            valid_batch_size=args1.valid_batch_size,
            max_length=tokenizer.model_max_length,
        )

        save_callback = ModelCheckpoint(
            monitor='valid_avg_loss_epoch',
            save_top_k=1,
            mode='min',
            filename='{classification}-{epoch}-{valid_avg_loss_epoch:.2f}-{val_mae:.2f}',
            dirpath=f'{check_path}',
            save_last=False,
        )

        model = longBertForClassification()

        trainer = pl.Trainer(max_epochs=args1.epoch, callbacks=[save_callback],
                             devices=device_list, accumulate_grad_batches = args1.accumulate_grad_batches,
                             log_every_n_steps=args1.logging_steps,
                             val_check_interval= args1.val_check_interval,
                             gradient_clip_val=args1.clip,
                             gradient_clip_algorithm="norm",
                             )
        trainer.fit(model, data_module)

        # 测试
        matching_files = [f for f in os.listdir(f'{check_path}')]
        for path_name in matching_files:
            bili_stage = False
            model_test = longBertForClassification.load_from_checkpoint(f"{check_path}/{path_name}")
            trainer_test = pl.Trainer(devices=device_list)
            for bili_i in [1]:
                txt_path_bili_i = f"XIN—chongpao_youxian-Ratio_Gai_clip_{args1.clip}_{args1.train_batch_size}_{args1.accumulate_grad_batches}/Dong_{args1.dong_layer}_{args1.shot}_div_{args1.div}/{args1.vul}_{args1.max_pos}"
                if not os.path.exists(f"{txt_path_bili_i}"):
                    os.makedirs(f"{txt_path_bili_i}")
                bili_stage = True
                average_metric_list_bili = []
                for test_i in range(args1.test_i):
                    sampled_names_test, sampled_labels_test = balanced_sampling(
                        remaining_names_samples_wai, remaining_labels_samples_wai, 1 / bili_i)

                    test_texts, test_labels = generate_texts_labels_test(sampled_names_test, sampled_labels_test)
                    test_data_module = Test_DataModule(
                        test_texts=test_texts,
                        test_labels=test_labels,
                        tokenizer=tokenizer,
                        test_batch_size=args1.test_batch_size,
                        max_length=tokenizer.model_max_length,
                    )

                    trainer_test.test(model_test, test_data_module)

            os.remove(f"{check_path}/{path_name}")
