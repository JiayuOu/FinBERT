# -*- coding: utf-8 -*-
print("="*50)
print("脚本开始运行")
print("="*50)

import torch
import pandas as pd
from sklearn.metrics import f1_score
from transformers import BertTokenizer, BertForSequenceClassification
from pathlib import Path

# ===================== 【固定绝对路径】 =====================
TEST_CSV_PATH = r"D:/学习/NLP/finance/FinBert/FinBERT/Fin-labeler/SC_2/test_SC_2.csv"
FINBERT_MODEL = "valuesimplex-ai-lab/FinBERT2-base"
BASELINE_MODEL = "bert-base-chinese"

MAX_LENGTH = 512
BATCH_SIZE = 4
DEVICE = "cpu" # 先用CPU测试！避免CUDA问题
# ==================================================


def load_test_data(csv_path):
    print(f"正在读取：{csv_path}")
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except:
        df = pd.read_csv(csv_path, encoding="gbk")

    print(f"读取成功！数据量：{len(df)}")
    print("前3行数据：")
    print(df.head(3))
    texts = df["text"].tolist()
    labels = df["label"].astype(int).tolist()
    return texts, labels


def predict(model, tokenizer, texts, max_length, batch_size, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            # tokenizer会自动处理padding和truncation
            # 对比微调时，pad的任务是交给collator
            # 微调：根据batch的句子动态pad，推理：直接pad到固定长度
            inputs = tokenizer(
                batch_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            predictions.extend(preds)
    return predictions


def evaluate_one_model(model_name, texts, labels):
    print(f"\n正在加载模型：{model_name}")
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name, num_labels=2, problem_type="single_label_classification"
    ).to(DEVICE)
    print("模型加载完成，开始推理...")
    preds = predict(model, tokenizer, texts, MAX_LENGTH, BATCH_SIZE, DEVICE)
    f1 = f1_score(labels, preds, average="weighted")
    print(f"{model_name} F1：{f1:.4f}")
    return round(f1, 4)


def main():
    texts, labels = load_test_data(TEST_CSV_PATH)
    f1_finbert = evaluate_one_model(FINBERT_MODEL, texts, labels)
    f1_baseline = evaluate_one_model(BASELINE_MODEL, texts, labels)

    print("\n===== 最终对比 =====")
    print(f"FinBERT2-base F1: {f1_finbert:.4f}")
    print(f"BERT基准模型 F1: {f1_baseline:.4f}")

main()