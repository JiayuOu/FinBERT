import os
import random
from dataclasses import dataclass

import torch.utils.data.dataset
from datasets import Dataset, load_dataset, concatenate_datasets
from transformers import DataCollatorForWholeWordMask

from utils import tensorize_batch
random.seed(42)


# dataset类关键实现以下函数，Dataloader需要调用取出一个batch的数据
'''
def __init__(self):     # 1. 初始化加载数据
def __getitem__(self, index):  # 2. 给 index → 返回一条数据
def __len__(self):      # 3. 返回总长度
'''
class DatasetForPretraining(torch.utils.data.Dataset):
    def __init__(self, data_dir):
        if os.path.isdir(data_dir):
            datasets = []
            for file in os.listdir(data_dir):
                print(f"Loading {file}")
                file = os.path.join(data_dir, file)
                datasets.append(self.load_dataset(file))
            self.dataset = concatenate_datasets(datasets)
        else:
            print(f"Loading {data_dir}")
            self.dataset = self.load_dataset(data_dir)

    def load_dataset(self, file):
        if file.endswith('.jsonl') or file.endswith('.json'):
            return load_dataset('json', data_files=file)['train']
        elif os.path.isdir(file):
            return Dataset.load_from_disk(file)
        else:
            raise NotImplementedError(f"Not support this file format:{file}")

    def __getitem__(self, item):
        return self.dataset[item]['text']

    def __len__(self):
        return len(self.dataset)


@dataclass
class mlmCollator(DataCollatorForWholeWordMask):
    max_seq_length: int = 512
    encoder_mlm_probability: float = 0.15

    def __call__(self, examples):
        input_ids_batch = []
        attention_mask_batch = []
        encoder_mlm_mask_batch = []


        # 前提：知晓模型的输入&父类有什么算法支持实现数据预处理
        # example是只有一个batch的数据（batch大小在TrainingArguments设置）
        for e in examples:
            # e = "我喜欢机器学习"
            # 分词+加特殊标记+转id：e_trunc = [101, 2769, 1599, 3614, 3322, 7474, 5050, 7339, 102]
            e_trunc = self.tokenizer.encode(e, max_length=self.max_seq_length, truncation=True)
            # id转字词：tokens = ['CLS', '我', '喜', '欢', '机', '器', '学', '习', 'SEP']
            tokens = [self.tokenizer._convert_id_to_token(tid) for tid in e_trunc]

            self.mlm_probability = self.encoder_mlm_probability
            # 父类自带的内部算法：生成掩码tokens
            # text_encoder_mlm_mask = [False, False, False, True, True, False, False, False]
            text_encoder_mlm_mask = self._whole_word_mask(tokens)

            # =====================================
            # 多余的代码？
            mask_set = []
            for _ in range(min(len(tokens), 128)):
                mask_set.append(self._whole_word_mask(tokens))
            # =====================================

            # 1、将ids存进batch：[……, [101, 2769, 1599, 3614, 3322, 7474, 5050, 7339, 102] ]
            input_ids_batch.append(torch.tensor(e_trunc))
            # 2、将attention_mask存进batch：[……, [1, 1, 1, 1, 1, 1, 1, 1, 1] ]
            attention_mask_batch.append(torch.tensor([1] * len(e_trunc)))
            # 第一个和最后一个不参与训练
            e_trunc[0] = -100
            e_trunc[-1] = -100

            # 3、将mask存进batch：[……, [False, False, False, True, True, False, False, False] ]
            encoder_mlm_mask_batch.append(torch.tensor(text_encoder_mlm_mask))

        # 填0对齐
        input_ids_batch = tensorize_batch(input_ids_batch, self.tokenizer.pad_token_id)
        attention_mask_batch = tensorize_batch(attention_mask_batch, 0)
        encoder_mlm_mask_batch = tensorize_batch(encoder_mlm_mask_batch, 0)
        # 变成
        # encoder_input_ids_batch = [101, 2769, 1599, 3614, 103, 103, 102]
        # encoder_labels_batch = [-100, -100, -100, -100, 3322, 7474, -100]
        encoder_input_ids_batch, encoder_labels_batch = self.torch_mask_tokens(input_ids_batch, encoder_mlm_mask_batch)

        batch = {
            "input_ids": encoder_input_ids_batch,
            "attention_mask": attention_mask_batch,
            "labels": encoder_labels_batch,
            # "examples":examples     #  run_mlm_getloss文件使用
        }

        return batch