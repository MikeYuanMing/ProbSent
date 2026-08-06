'''
相较于V1版本的修改情况：
    对于过长的文本，如wikipedia_human.jsonl和wikihow_human.jsonl，采取了token截断，根据MAX_WORD_LEN，来对text进行截断
'''

import os
import re
import json
import glob
import torch
import nltk
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from nltk.sentiment import SentimentIntensityAnalyzer

# ==========================================
# Config
# ==========================================
DATA_DIR = "./dataset/m4gtpart"
SAVE_DIR = "./dataset/m4gtpart/feature"
MAX_WORD_LEN = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAMES = [
    "openai-community/gpt2-xl",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3-4B",
    r"D:\ym\ProbSent\models\Llama-3.2-1B"
]
# MODEL_NAMES = [
#     "gpt2",
#     "Qwen/Qwen2.5-0.5B",
# ]
# MODEL_NAMES = [
#     "openai-community/gpt2-xl",
#     "Qwen/Qwen2.5-0.5B",
#     "Qwen/Qwen3-4B",
#     "Qwen/Qwen3.5-9B",
#     r"D:\ym\ProbSent\models\Llama-3.2-1B"
# ]
# MODEL_NAMES = [
#     r"D:\zzw\seqxgpt\models\gpt2",
#     r"D:\zzw\seqxgpt\models\gptj",
#     r"D:\zzw\seqxgpt\models\gptneo",
#     r"D:\zzw\seqxgpt\models\llama",
#     r"D:\zzw\seqxgpt\models\qwen2.5"
# ]

os.makedirs(SAVE_DIR, exist_ok=True)

nltk.download("vader_lexicon")
sia = SentimentIntensityAnalyzer()

# ==========================================
# Load LLMs
# ==========================================
print("Loading LLMs...")
tokenizers = []
models = []

for name in MODEL_NAMES:
    tokenizer = AutoTokenizer.from_pretrained(
        name,
        trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
    ).to(DEVICE)

    model.eval()

    tokenizers.append(tokenizer)
    models.append(model)

print("Models loaded.")

# ==========================================
# Word Split with Character Offsets
# punctuation also treated as word
# ==========================================
def split_words_with_offsets(text):
    pattern = r"\w+|[^\w\s]"

    words = []
    spans = []

    for match in re.finditer(pattern, text, re.UNICODE):
        words.append(match.group())
        spans.append((match.start(), match.end()))

    return words, spans


# ==========================================
# Sentiment
# ==========================================
def get_sentiment_features(words):
    scores = []
    for w in words:
        score = sia.polarity_scores(w)["compound"]
        scores.append(score)
    return scores


# ==========================================
# Token Log Probabilities + Offsets
# ==========================================
@torch.no_grad()
def get_token_log_probs_with_offsets(text, tokenizer, model):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=True    #确保context过长时，被截断
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    offsets = encoded["offset_mapping"][0].tolist()

    outputs = model(input_ids=input_ids)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    log_probs = torch.log_softmax(shift_logits, dim=-1)

    token_log_probs = log_probs.gather(
        2,
        shift_labels.unsqueeze(-1)
    ).squeeze(-1)

    token_log_probs = torch.cat([
        torch.tensor([0.0], device=DEVICE),
        token_log_probs[0]
    ])

    return offsets, token_log_probs.cpu().tolist()


# ==========================================
# Span Overlap
# ==========================================
def overlap(span1, span2):
    s1, e1 = span1
    s2, e2 = span2
    return max(s1, s2) < min(e1, e2)


# ==========================================
# Strict Alignment using offset_mapping
# ==========================================
def strict_align_token_features_to_words(
    word_spans,
    token_offsets,
    token_probs
):
    word_features = []

    for wspan in word_spans:
        matched_probs = []

        for tok_span, prob in zip(token_offsets, token_probs):
            tstart, tend = tok_span

            # skip special token
            if tstart == tend:
                continue

            if overlap(wspan, tok_span):
                matched_probs.append(prob)

        if len(matched_probs) == 0:
            word_features.append(0.0)
        else:
            word_features.append(
                sum(matched_probs) / len(matched_probs)
            )

    return word_features


# ==========================================
# Extract Features for Single Text
# ==========================================
def extract_text_features(text):
    words, word_spans = split_words_with_offsets(text)

    original_word_len = len(words)
    effective_len = min(original_word_len, MAX_WORD_LEN)

    if original_word_len > MAX_WORD_LEN:
        cutoff_char=word_spans[MAX_WORD_LEN-1][1]
        text = text[:cutoff_char]
        words, word_spans = split_words_with_offsets(text)

    words = words[:MAX_WORD_LEN]
    word_spans = word_spans[:MAX_WORD_LEN]

    sentiment_features = get_sentiment_features(words)

    lm_features = []

    for tokenizer, model in zip(tokenizers, models):
        token_offsets, token_probs = get_token_log_probs_with_offsets(
            text,
            tokenizer,
            model
        )

        aligned_features = strict_align_token_features_to_words(
            word_spans,
            token_offsets,
            token_probs
        )

        lm_features.append(aligned_features)

    feature_matrix = lm_features + [sentiment_features]

    feature_tensor = torch.tensor(
        feature_matrix,
        dtype=torch.float32
    )

    current_len = feature_tensor.shape[1]

    if current_len < MAX_WORD_LEN:
        pad = torch.zeros(
            feature_tensor.shape[0],
            MAX_WORD_LEN - current_len
        )
        feature_tensor = torch.cat(
            [feature_tensor, pad],
            dim=1
        )

    elif current_len > MAX_WORD_LEN:
        feature_tensor = feature_tensor[:, :MAX_WORD_LEN]

    mask = torch.zeros(MAX_WORD_LEN, dtype=torch.long)
    mask[:effective_len] = 1

    return feature_tensor, effective_len, mask


# ==========================================
# Process One JSONL File
# ==========================================
def process_jsonl(filepath):
    feature_rows = []
    lengths = []
    masks = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=os.path.basename(filepath)):
            sample = json.loads(line)

            if "text" not in sample:
                continue

            text = sample["text"]

            if not isinstance(text, str):
                continue

            features, length, mask = extract_text_features(text)

            feature_rows.append(features)
            lengths.append(length)
            masks.append(mask)

    if len(feature_rows) == 0:
        return None

    all_features = torch.stack(feature_rows)
    all_lengths = torch.tensor(lengths, dtype=torch.long)
    all_masks = torch.stack(masks)

    return {
        "features": all_features,
        "lengths": all_lengths,
        "masks": all_masks
    }


# ==========================================
# Main
# ==========================================
def main():
    jsonl_files = glob.glob(
        os.path.join(DATA_DIR, "*.jsonl")
    )

    print(f"Found {len(jsonl_files)} jsonl files.")

    for filepath in jsonl_files:
        print(f"\nProcessing: {filepath}")

        result = process_jsonl(filepath)

        if result is None:
            print("No valid samples found.")
            continue

        filename = os.path.basename(filepath)
        save_name = filename.replace(".jsonl", ".pt")
        save_path = os.path.join(SAVE_DIR, save_name)

        torch.save(result, save_path)

        print(f"Saved to: {save_path}")
        print("Feature Shape:", result["features"].shape)
        print("Lengths Shape:", result["lengths"].shape)
        print("Masks Shape:", result["masks"].shape)


if __name__ == "__main__":
    main()