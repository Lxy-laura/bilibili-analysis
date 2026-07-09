"""
标题分析模块 —— 情感分析升级
升级点：
  1. 用 SnowNLP 做情感打分（替代手动列举情感词）
  2. 标题长度与播放量关系（带ANOVA检验）
  3. 情感倾向与播放量的关系（带统计检验）
  4. 情感极性分析（标题情绪是否影响播放量）

注意：SnowNLP 基于电商评论训练，对视频标题的情感判断不一定准确，
      这是已知的局限。更专业的做法是用 BERT 微调或领域情感词典。
"""
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import stats

try:
    from snownlp import SnowNLP
    HAS_SNOWNLP = True
except ImportError:
    HAS_SNOWNLP = False
    print("警告: 未安装 snownlp，将使用简化版情感分析。安装: pip install snownlp")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 备用情感词典（当 SnowNLP 不可用时使用，比原来的硬编码更系统）
SENTIMENT_POSITIVE = {
    '揭秘', '震惊', '必看', '干货', '技巧', '攻略', '最全', '新手', '入门', '实战',
    '精彩', '巅峰', '神级', '极限', '独家', '首发', '冠军', '完美', '顶级', '震撼',
    '收藏', '推荐', '必玩', '教程', '详解', '完整', '高清', '福利', '合集', '盘点',
}
SENTIMENT_NEGATIVE = {
    '翻车', '踩坑', '后悔', '失败', '错误', '问题', '翻车现场', '惨败', '崩溃',
    '尴尬', '无奈', '吐槽', '坑爹', '劝退', '警告', '注意', '危险', '严重',
}


def get_sentiment_score(text):
    """获取情感得分 (0-1，越接近1越正面)
    优先用 SnowNLP，不可用时用情感词典计数法。
    """
    text = str(text)
    if HAS_SNOWNLP:
        try:
            s = SnowNLP(text)
            return s.sentiments
        except:
            pass

    # 备用：情感词典计数法
    pos_count = sum(1 for w in SENTIMENT_POSITIVE if w in text)
    neg_count = sum(1 for w in SENTIMENT_NEGATIVE if w in text)
    total = pos_count + neg_count
    if total == 0:
        return 0.5  # 中性
    return pos_count / total


def title_length_analysis(df):
    """标题长度与播放量关系（带ANOVA检验）"""
    print("=" * 60)
    print("1. 标题长度与播放量关系")
    print("=" * 60)

    df['title_length'] = df['title'].str.len()

    length_stats = df.groupby(
        pd.cut(df['title_length'], bins=[0, 15, 30, 45, 60, float('inf')],
               labels=['0-15字', '15-30字', '30-45字', '45-60字', '60字以上'])
    )['view'].agg(['mean', 'count'])
    print(length_stats)

    # ANOVA检验
    groups = []
    for label in ['0-15字', '15-30字', '30-45字', '45-60字', '60字以上']:
        group_data = df[pd.cut(df['title_length'],
                               bins=[0, 15, 30, 45, 60, float('inf')],
                               labels=['0-15字', '15-30字', '30-45字', '45-60字', '60字以上']) == label]['view']
        if len(group_data) > 0:
            groups.append(group_data)

    if len(groups) >= 2:
        f_stat, p_value = stats.f_oneway(*groups)
        print(f"\nANOVA: F={f_stat:.4f}, p={p_value:.4f}")
        if p_value < 0.05:
            print("结论: 不同标题长度的播放量差异显著。")
        else:
            print("结论: 差异不显著，可能是随机的。")

    # 保存图表
    plt.figure(figsize=(12, 6))
    length_stats['mean'].plot(kind='bar', color='orange')
    plt.title('标题长度与播放量关系')
    plt.xlabel('标题长度')
    plt.ylabel('平均播放量')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'title_length.png'), dpi=300)
    plt.close()
    print("图表已保存")


def sentiment_analysis(df):
    """情感分析：标题情感倾向与播放量关系"""
    print("\n" + "=" * 60)
    print("2. 标题情感分析")
    print("=" * 60)

    method = "SnowNLP" if HAS_SNOWNLP else "情感词典计数法"
    print(f"情感分析方法: {method}")
    if not HAS_SNOWNLP:
        print("  (注: SnowNLP基于电商评论训练，对视频标题可能不够准确)")

    # 计算每个标题的情感得分
    df['sentiment_score'] = df['title'].apply(get_sentiment_score)

    # 情感分布
    print(f"\n情感得分分布:")
    print(f"  均值: {df['sentiment_score'].mean():.4f}")
    print(f"  中位数: {df['sentiment_score'].median():.4f}")
    print(f"  标准差: {df['sentiment_score'].std():.4f}")

    # 分组：正面/中性/负面
    df['sentiment_group'] = pd.cut(df['sentiment_score'],
                                    bins=[0, 0.4, 0.6, 1.0],
                                    labels=['负面', '中性', '正面'])

    print("\n各情感组播放量:")
    sentiment_stats = df.groupby('sentiment_group')['view'].agg(['mean', 'count'])
    print(sentiment_stats)

    # t检验：正面 vs 负面
    positive = df[df['sentiment_group'] == '正面']['view']
    negative = df[df['sentiment_group'] == '负面']['view']

    if len(positive) >= 5 and len(negative) >= 5:
        t_stat, p_value = stats.ttest_ind(positive, negative, equal_var=False)
        print(f"\n正面 vs 负面 t检验: t={t_stat:.4f}, p={p_value:.4f}")
        if p_value < 0.05:
            print("结论: 情感倾向对播放量有显著影响。")
        else:
            print("结论: 情感倾向对播放量影响不显著。")
    else:
        print("\n样本不足，无法做t检验")

    print("\n局限说明:")
    print("  - SnowNLP 基于电商评论训练，对视频标题的情感理解有限")
    print("  - 更专业的做法：用 BERT 微调，或用领域专属情感词典")
    print("  - 标题的情感往往是'吸引眼球'式的，与商品评论的情感逻辑不同")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"加载数据: {len(df)} 条\n")

    title_length_analysis(df)
    sentiment_analysis(df)


if __name__ == "__main__":
    main()
