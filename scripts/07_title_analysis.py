import pandas as pd
import jieba
from collections import Counter
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    print("=" * 50)
    print("标题长度分析")
    print("=" * 50)

    df['title_length'] = df['title'].str.len()
    length_stats = df.groupby(pd.cut(df['title_length'], bins=[0, 15, 30, 45, 60, float('inf')],
                                     labels=['0-15字', '15-30字', '30-45字', '45-60字', '60字以上']))['view'].mean()
    print(length_stats)
    print(f"最佳标题长度: {length_stats.idxmax()}")

    plt.figure(figsize=(12, 6))
    length_stats.plot(kind='bar', color='orange')
    plt.title('标题长度与播放量关系')
    plt.xlabel('标题长度')
    plt.ylabel('平均播放量')
    plt.tight_layout()
    plt.savefig('../output/title_length.png', dpi=300)
    plt.close()

    print("\n" + "=" * 50)
    print("标题情感词分析")
    print("=" * 50)

    positive_words = ['揭秘', '震惊', '必看', '干货', '技巧', '攻略', '最全', '新手', '入门', '实战']
    negative_words = ['翻车', '踩坑', '后悔', '失败', '错误', '问题']

    df['positive_count'] = df['title'].apply(lambda x: sum(1 for w in positive_words if w in str(x)))
    df['negative_count'] = df['title'].apply(lambda x: sum(1 for w in negative_words if w in str(x)))

    pos_effect = df.groupby('positive_count')['view'].mean()
    neg_effect = df.groupby('negative_count')['view'].mean()

    print("含正向词数量与播放量:")
    print(pos_effect)
    print("\n含负向词数量与播放量:")
    print(neg_effect)


if __name__ == "__main__":
    main()