import json
import os
import pickle

import matplotlib.pyplot as plt
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# 下载VADER词典（首次运行需要）
nltk.download("vader_lexicon")

########################################################################
# 文件路径
########################################################################
human_file = "./dataset/IMDB/IMDB_human.jsonl"
llama_file = "./dataset/IMDB/IMDB_llama.jsonl"

# 本地缓存
cache_path = "./dataset/IMDB/word_sentiment_cache.pkl"

########################################################################
# 加载缓存
########################################################################
if os.path.exists(cache_path):
    with open(cache_path, "rb") as f:
        sentiment_cache = pickle.load(f)
    print(f"Loaded cache: {len(sentiment_cache)} words")
else:
    sentiment_cache = {}
    print("Create new cache.")

########################################################################
# 初始化VADER
########################################################################
sia = SentimentIntensityAnalyzer()


def get_word_sentiment(word):
    """
    获取一个word的compound情感得分
    优先从缓存读取
    """
    word = word.lower()

    if word in sentiment_cache:
        return sentiment_cache[word]

    score = sia.polarity_scores(word)["compound"]
    sentiment_cache[word] = score
    return score


def process_jsonl(file_path):
    """
    返回：
        所有word对应的compound得分列表
    """
    sentiment_list = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)

            text = obj["text"]

            # nltk分词
            words = nltk.word_tokenize(text)

            for word in words:
                score = get_word_sentiment(word)
                sentiment_list.append(score)

    return sentiment_list


########################################################################
# 处理两个文件
########################################################################
print("Processing human...")
word_sentiment_human = process_jsonl(human_file)

print("Processing llama...")
word_sentiment_llama = process_jsonl(llama_file)

########################################################################
# 保存缓存
########################################################################
with open(cache_path, "wb") as f:
    pickle.dump(sentiment_cache, f)

print(f"Cache saved: {len(sentiment_cache)} words")

########################################################################
# 输出统计信息
########################################################################
print(f"Human words : {len(word_sentiment_human)}")
print(f"Llama words : {len(word_sentiment_llama)}")

########################################################################
# 删除情感得分为0的项
########################################################################
word_sentiment_human = [x for x in word_sentiment_human if x != 0]
word_sentiment_llama = [x for x in word_sentiment_llama if x != 0]

print(f"Human non-zero words : {len(word_sentiment_human)}")
print(f"Llama non-zero words : {len(word_sentiment_llama)}")

########################################################################
# 绘制分布曲线（KDE）
########################################################################
plt.figure(figsize=(10, 6))

# plt.hist(
#     word_sentiment_human,
#     bins=100,
#     density=True,
#     alpha=0.25,
#     color="blue"
# )
#
# plt.hist(
#     word_sentiment_llama,
#     bins=100,
#     density=True,
#     alpha=0.25,
#     color="red"
# )

# KDE曲线
try:
    from scipy.stats import gaussian_kde
    import numpy as np

    x = np.linspace(-1, 1, 500)

    kde_human = gaussian_kde(word_sentiment_human)
    kde_llama = gaussian_kde(word_sentiment_llama)

    plt.plot(
        x,
        kde_human(x),
        color="blue",
        linewidth=2,
        label="Orgin"
    )

    plt.plot(
        x,
        kde_llama(x),
        color="red",
        linewidth=2,
        label="Rewritten"
    )

except Exception:
    print("Scipy is not installed, only histogram is plotted.")

# 填充曲线下方区域（可选）
plt.fill_between(x, kde_human(x), alpha=0.2, color="blue")
plt.fill_between(x, kde_llama(x), alpha=0.2, color="red")

plt.xlim([-1, 1])

plt.xlabel("Word-level Sentiment Score")
plt.ylabel("Density")
plt.title("Word-level Sentiment Distribution")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.show()



'''
运行结果：
Loaded cache: 76023 words
Processing human...
Processing llama...
Cache saved: 76023 words
Human words : 3055871
Llama words : 3131500
Human non-zero words : 246487
Llama non-zero words : 263278
'''