import pandas as pd
import json
import re
import time
from tqdm import tqdm
import ollama
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# 下载VADER词典（首次运行需要）
nltk.download('vader_lexicon')

# 初始化情感分析器
sia = SentimentIntensityAnalyzer()

# 文件路径
INPUT_CSV = "./dataset/IMDB/IMDB_split/IMDB_part_3.csv"
OUTPUT_JSONL = "./dataset/IMDB/IMDB_split/rewrittenIMDB_part_3.jsonl"

# 模型名称（根据本地ollama模型修改）
MODEL_NAME = "llama3.1:8b"


def clean_text(text):
    """
    清理特殊符号
    """
    if not isinstance(text, str):
        return " "

    # 删除 HTML 标签
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    # 删除换行符
    text = text.replace("\r", " ")
    text = text.replace("\n", " ")

    # 合并多空格
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def count_words(text):
    """
    按空格统计 word 数
    """
    return len(text.split())


def build_prompt(text):
    """
    构造 Prompt
    """
    prompt = f"""
    Please Rewrite the following movie review while preserving its original meaning. Review: {text}
    """
    return prompt


def rewrite_text(text):
    """
    调用 Ollama 进行改写
    """
    prompt = build_prompt(text)

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a paraphrasing assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            'temperature':0.7,
            'top_p':0.9
        }
    )

    rewritten = response["message"]["content"]

    # 删除换行符
    rewritten = rewritten.replace("\n", " ")
    rewritten = rewritten.replace("\r", " ")
    rewritten = re.sub(r"\s+", " ", rewritten).strip()

    return rewritten


def sentiment_score(text):
    """
    获取 compound sentiment score
    """
    score = sia.polarity_scores(text)
    return score["compound"]


def process_dataset():
    """
    处理整个 IMDB 数据集
    """
    df = pd.read_csv(INPUT_CSV)

    total = len(df)
    processed = 0
    skipped = 0

    with open(OUTPUT_JSONL, "w", encoding="utf-8") as fout:

        for idx, row in tqdm(df.iterrows(), total=total):
            review = row["review"]

            # 清洗文本
            review = clean_text(review)

            word_count = count_words(review)

            # 长度过滤
            if word_count < 50 or word_count > 500:
                skipped += 1
                continue

            try:
                origin = review

                # 原文情感
                origin_sentiment = sentiment_score(origin)

                # 改写
                rewritten = rewrite_text(origin)

                # 改写后情感
                rewritten_sentiment = sentiment_score(rewritten)

                # 保存对象
                result = {
                    "origin": origin,
                    "origin_sentiment": origin_sentiment,
                    "rewritten": rewritten,
                    "rewritten_sentiment": rewritten_sentiment
                }

                fout.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )

                processed += 1

                # 防止请求过快（可选）
                time.sleep(0.2)

            except Exception as e:
                print(f"Error at row {idx}: {e}")
                continue

    print("\nDone.")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    process_dataset()