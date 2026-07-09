"""
文本分析模块 —— TF-IDF + LDA主题模型
升级点：
  1. TF-IDF：不仅看词频，还考虑词的"区分度"（逆文档频率）
  2. LDA主题模型：无监督发现视频标题中的潜在主题
  3. 系统化停用词处理
  4. 关键词与播放量的关联分析（带统计检验）
"""
import pandas as pd
import numpy as np
import os
import jieba
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# 系统化的停用词表（比原来30个更全面）
STOP_WORDS = set([
    # 助词
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一个', '上', '也', '很',
    '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这', '这个', '那',
    '那个', '与', '及', '或', '把', '被', '让', '给', '向', '从', '对', '为', '以', '于',
    # 代词/量词
    '一', '二', '三', '什么', '怎么', '为什么', '多少', '可以', '能', '能不', '能没有',
    # 标点/符号
    '【', '】', '《', '》', '"', '"', ''', ''', '...', '—', '·', '！', '？', '，', '。', '、',
    # 常见无意义词
    '视频', '这个', '一个', '可以', '真的', '其实', '就是', '这么', '那么', '一些', '这样',
    '那样', '因为', '所以', '但是', '不过', '然后', '现在', '已经', '还是', '只是', '只有',
])


def tokenize(text):
    """jieba分词 + 去停用词 + 过滤单字"""
    words = jieba.lcut(str(text))
    return [w for w in words if w not in STOP_WORDS and len(w) > 1 and w.strip()]


def word_frequency_analysis(df):
    """词频分析（基础）"""
    print("=" * 60)
    print("1. 词频分析")
    print("=" * 60)

    all_words = []
    for title in df['title']:
        all_words.extend(tokenize(title))

    word_counts = Counter(all_words)
    print("TOP20高频词:")
    for word, count in word_counts.most_common(20):
        print(f"  {word}: {count}次")
    return word_counts


def tfidf_analysis(df):
    """TF-IDF分析
    TF-IDF = 词频(TF) × 逆文档频率(IDF)
    - TF：词在当前文档出现频率
    - IDF：log(文档总数 / 包含该词的文档数)
    一个词在很多文档都出现（如"视频"），IDF低，TF-IDF低，不重要。
    一个词只在少数文档出现但频率高，IDF高，TF-IDF高，有区分度。
    """
    print("\n" + "=" * 60)
    print("2. TF-IDF 分析（考虑词的区分度）")
    print("=" * 60)

    # 准备分词后的文本
    df['title_tokenized'] = df['title'].apply(lambda x: ' '.join(tokenize(x)))

    # 用 TfidfVectorizer
    vectorizer = TfidfVectorizer(max_features=100)
    tfidf_matrix = vectorizer.fit_transform(df['title_tokenized'])

    # 计算每个词的平均TF-IDF
    feature_names = vectorizer.get_feature_names_out()
    avg_tfidf = tfidf_matrix.mean(axis=0).A1
    tfidf_scores = pd.DataFrame({
        'word': feature_names,
        'avg_tfidf': avg_tfidf
    }).sort_values('avg_tfidf', ascending=False)

    print("TOP20 TF-IDF关键词（区分度最高的词）:")
    for _, row in tfidf_scores.head(20).iterrows():
        print(f"  {row['word']}: {row['avg_tfidf']:.4f}")

    return tfidf_scores, vectorizer, tfidf_matrix


def keyword_view_correlation(df, word_counts):
    """关键词与播放量的关联分析（带t检验）"""
    print("\n" + "=" * 60)
    print("3. 关键词与播放量关联分析（带统计检验）")
    print("=" * 60)

    top_words = [w for w, _ in word_counts.most_common(30)]
    results = []

    for word in top_words:
        has_word = df[df['title'].str.contains(word, na=False)]
        no_word = df[~df['title'].str.contains(word, na=False)]

        if len(has_word) >= 3 and len(no_word) > 0:
            mean_has = has_word['view'].mean()
            mean_no = no_word['view'].mean()
            ratio = mean_has / mean_no if mean_no > 0 else 0

            # t检验：含关键词的播放量 vs 不含的
            t_stat, p_value = stats.ttest_ind(has_word['view'], no_word['view'],
                                               equal_var=False)
            results.append({
                'word': word,
                'ratio': ratio,
                'mean_has': mean_has,
                'mean_no': mean_no,
                'p_value': p_value,
                'n_has': len(has_word),
                'significant': p_value < 0.05
            })

    result_df = pd.DataFrame(results).sort_values('ratio', ascending=False)

    print("\n正向关键词（含该词的视频播放量更高）:")
    for _, r in result_df.head(10).iterrows():
        sig = "✓显著" if r['significant'] else "✗不显著"
        print(f"  {r['word']}: {r['ratio']:.2f}倍 (p={r['p_value']:.4f} {sig}, n={r['n_has']})")

    print("\n负向关键词（含该词的视频播放量更低）:")
    for _, r in result_df.tail(5).iterrows():
        sig = "✓显著" if r['significant'] else "✗不显著"
        print(f"  {r['word']}: {r['ratio']:.2f}倍 (p={r['p_value']:.4f} {sig}, n={r['n_has']})")

    print("\n解读: 只有 p<0.05 的关键词，其与播放量的关联才具有统计学意义。")
    print("      不显著的关键词，差异可能是随机的。")


def lda_topic_model(df):
    """LDA主题模型
    LDA（潜在狄利克雷分配）是一种无监督学习方法：
    - 假设每篇文档由多个主题按某种比例混合而成
    - 每个主题由一组词的概率分布表示
    - 算法自动从文档中"反推"出这些主题
    适合发现视频标题中隐藏的话题分类。
    """
    print("\n" + "=" * 60)
    print("4. LDA主题模型（发现潜在话题）")
    print("=" * 60)

    df['title_tokenized'] = df['title'].apply(lambda x: ' '.join(tokenize(x)))

    # 用词频向量化（LDA通常用词频而非TF-IDF）
    vectorizer = TfidfVectorizer(max_features=200, use_idf=False, norm=None)
    X = vectorizer.fit_transform(df['title_tokenized'])
    feature_names = vectorizer.get_feature_names_out()

    # 训练LDA，假设5个主题
    n_topics = 5
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                     max_iter=20)
    lda.fit(X)

    print(f"发现 {n_topics} 个潜在主题:\n")
    for topic_idx, topic in enumerate(lda.components_):
        # 每个主题取权重最高的10个词
        top_words_idx = topic.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_words_idx]
        print(f"主题{topic_idx + 1}: {', '.join(top_words)}")

    # 每个视频属于哪个主题
    doc_topics = lda.transform(X)
    df['dominant_topic'] = doc_topics.argmax(axis=1)

    # 各主题的播放量
    print("\n各主题平均播放量:")
    topic_view = df.groupby('dominant_topic')['view'].agg(['mean', 'count'])
    for topic_idx, row in topic_view.iterrows():
        print(f"  主题{topic_idx + 1}: 均值 {row['mean']:,.0f} (n={int(row['count'])})")


def main():
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"加载数据: {len(df)} 条\n")

    word_counts = word_frequency_analysis(df)
    tfidf_scores, _, _ = tfidf_analysis(df)
    keyword_view_correlation(df, word_counts)
    lda_topic_model(df)


if __name__ == "__main__":
    main()
