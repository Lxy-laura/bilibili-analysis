import pandas as pd
import jieba
from collections import Counter


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    print("=" * 50)
    print("标题高频词分析")
    print("=" * 50)

    all_titles = " ".join(df['title'].astype(str))
    words = jieba.lcut(all_titles)

    stop_words = ['的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一个', '上', '也', '很', '到',
                  '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '这个', '那', '那个']
    filtered_words = [word for word in words if word not in stop_words and len(word) > 1]

    word_counts = Counter(filtered_words)
    print("TOP20高频词:")
    for word, count in word_counts.most_common(20):
        print(f"{word}: {count}次")

    print("\n" + "=" * 50)
    print("关键词与播放量相关性")
    print("=" * 50)

    top_words = [word for word, _ in word_counts.most_common(30)]
    word_effect = {}

    for word in top_words:
        has_word = df[df['title'].str.contains(word, na=False)]
        no_word = df[~df['title'].str.contains(word, na=False)]

        if len(has_word) >= 3 and len(no_word) > 0:
            ratio = has_word['view'].mean() / no_word['view'].mean()
            word_effect[word] = ratio

    print("正向关键词（提升播放量）:")
    for word, ratio in sorted(word_effect.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"{word}: {ratio:.2f}倍")

    print("\n负向关键词（降低播放量）:")
    for word, ratio in sorted(word_effect.items(), key=lambda x: x[1])[:5]:
        print(f"{word}: {ratio:.2f}倍")


if __name__ == "__main__":
    main()