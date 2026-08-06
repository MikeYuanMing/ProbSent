import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

# 输入文件
input_file = "./dataset/IMDB/rewrittenIMDB.jsonl"

origin_scores = []
rewritten_scores = []

# 读取 jsonl 文件
with open(input_file, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue

        try:
            item = json.loads(line)

            if "origin_sentiment" in item:
                origin_scores.append(float(item["origin_sentiment"]))

            if "rewritten_sentiment" in item:
                rewritten_scores.append(float(item["rewritten_sentiment"]))

        except Exception as e:
            print(f"第 {line_num} 行解析失败: {e}")

# 转换为 numpy 数组
origin_scores = np.array(origin_scores)
rewritten_scores = np.array(rewritten_scores)
print('num of orgin text: '+str(len(origin_scores)))
print('num of rewritten text: '+str(len(rewritten_scores)))

# 构建 KDE
origin_kde = gaussian_kde(origin_scores)
rewritten_kde = gaussian_kde(rewritten_scores)

# 生成横坐标
x = np.linspace(-1, 1, 500)

# 绘图
plt.figure(figsize=(10, 6))

plt.plot(
    x,
    origin_kde(x),
    color="blue",
    linewidth=2,
    label="Origin"
)

plt.plot(
    x,
    rewritten_kde(x),
    color="red",
    linewidth=2,
    label="Rewritten"
)

# 填充曲线下方区域（可选）
plt.fill_between(x, origin_kde(x), alpha=0.2, color="blue")
plt.fill_between(x, rewritten_kde(x), alpha=0.2, color="red")

plt.xlabel("Document-level Sentiment Score")
plt.ylabel("Density")
plt.title("Document-level Sentiment Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.xlim(-1, 1)

plt.tight_layout()
plt.show()