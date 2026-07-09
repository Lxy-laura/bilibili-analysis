"""
探索性数据分析（EDA）模块 —— 加入统计检验
功能：
  1. 描述性统计（均值、中位数、分位数）
  2. 假设检验：ANOVA 检验不同时长区间的播放量差异是否显著
  3. 置信区间：用 bootstrap 计算均值的 95% 置信区间
  4. 效应量：Cohen's d 衡量差异的实际意义
  5. 分层分析：控制分区变量后重新分析发布时间（解决混淆变量问题）
  6. 实验组 vs 对照组对比（验证幸存者偏差的影响）
"""
import pandas as pd
import numpy as np
import os
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def bootstrap_ci(data, n_bootstrap=1000, ci=95):
    """用 Bootstrap 方法计算均值的置信区间
    Bootstrap：有放回地从原数据中重复采样，计算每次的均值，
    取这些均值的分位数作为置信区间。无需假设数据分布。
    """
    means = []
    data = np.array(data)
    n = len(data)
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        means.append(sample.mean())
    lower = np.percentile(means, (100 - ci) / 2)
    upper = np.percentile(means, 100 - (100 - ci) / 2)
    return lower, upper


def cohens_d(group1, group2):
    """计算 Cohen's d 效应量
    衡量两组均值差异相对于标准差的大小。
    解读：|d|<0.2 小效应，0.2-0.5 中效应，0.5-0.8 大效应，>0.8 极大效应
    即使 p 值显著，效应量小也说明实际意义有限。
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def descriptive_stats(df):
    """描述性统计"""
    print("=" * 60)
    print("1. 描述性统计")
    print("=" * 60)
    print(f"视频总数: {len(df)}")
    print(f"播放量均值: {df['view'].mean():,.0f}")
    print(f"播放量中位数: {df['view'].median():,.0f}")
    print(f"播放量标准差: {df['view'].std():,.0f}")
    print(f"播放量最小值: {df['view'].min():,.0f}")
    print(f"播放量最大值: {df['view'].max():,.0f}")
    print(f"平均时长: {df['duration_min'].mean():.1f}分钟")


def anova_duration_test(df):
    """ANOVA 检验：不同时长区间的播放量差异是否显著
    H0（原假设）：所有时长区间的播放量均值相等
    H1（备择假设）：至少有一个区间的均值不同
    若 p < 0.05，拒绝 H0，认为差异显著。
    """
    print("\n" + "=" * 60)
    print("2. ANOVA检验：不同时长区间的播放量差异")
    print("=" * 60)

    duration_view = df.groupby('duration_interval')['view'].agg(['mean', 'count'])
    print("\n各时长区间统计:")
    print(duration_view)

    # 为每个时长区间准备数据
    groups = []
    for interval in df['duration_interval'].dropna().unique():
        group_data = df[df['duration_interval'] == interval]['view']
        groups.append(group_data)

    # 执行 ANOVA
    f_stat, p_value = stats.f_oneway(*groups)
    print(f"\nF统计量: {f_stat:.4f}")
    print(f"p值: {p_value:.4f}")

    if p_value < 0.05:
        print("结论: p < 0.05，拒绝原假设，不同时长区间的播放量差异显著。")
    else:
        print("结论: p >= 0.05，不能拒绝原假设，差异可能由随机因素导致。")

    # 置信区间
    print("\n各时长区间播放量均值的95%置信区间:")
    for interval in df['duration_interval'].dropna().unique():
        group_data = df[df['duration_interval'] == interval]['view']
        if len(group_data) >= 5:  # 样本太少置信区间没意义
            lower, upper = bootstrap_ci(group_data)
            print(f"  {interval}: {group_data.mean():,.0f} [{lower:,.0f}, {upper:,.0f}] (n={len(group_data)})")


def duration_effect_size(df):
    """效应量分析：最佳时长 vs 其他时长"""
    print("\n" + "=" * 60)
    print("3. 效应量分析（Cohen's d）")
    print("=" * 60)

    duration_view = df.groupby('duration_interval')['view'].mean()
    best_interval = duration_view.idxmax()
    best_data = df[df['duration_interval'] == best_interval]['view']
    other_data = df[df['duration_interval'] != best_interval]['view']

    d = cohens_d(best_data, other_data)
    print(f"最佳时长区间: {best_interval} (均值 {best_data.mean():,.0f})")
    print(f"其他区间均值: {other_data.mean():,.0f}")
    print(f"Cohen's d = {d:.4f}")

    if abs(d) < 0.2:
        effect = "小效应（实际意义有限）"
    elif abs(d) < 0.5:
        effect = "中效应"
    elif abs(d) < 0.8:
        effect = "大效应"
    else:
        effect = "极大效应"
    print(f"效应解读: {effect}")


def stratified_publish_hour(df):
    """分层分析：控制分区变量后分析发布时间
    解决"最佳发布时间1:00"的混淆变量问题。
    做法：在每个分区内单独看发布时间与播放量的关系，
    排除"游戏区喜欢深夜发且本身流量高"的混淆。
    """
    print("\n" + "=" * 60)
    print("4. 分层分析：控制分区后的发布时间效应")
    print("=" * 60)

    # 整体最优发布时间（未控制分区）
    hour_view_overall = df.groupby('publish_hour')['view'].mean()
    best_hour_overall = hour_view_overall.idxmax()
    print(f"整体最佳发布时间(未控制分区): {best_hour_overall}:00")
    print(f"  均值播放量: {hour_view_overall.max():,.0f}")

    # 分层：每个分区的最佳发布时间
    print("\n各分区内部最佳发布时间:")
    top_categories = df['tname'].value_counts().head(5).index
    for cat in top_categories:
        cat_df = df[df['tname'] == cat]
        if len(cat_df) < 10:
            continue
        cat_hour_view = cat_df.groupby('publish_hour')['view'].mean()
        if len(cat_hour_view) > 0:
            best_hour = cat_hour_view.idxmax()
            print(f"  {cat}: 最佳时间 {best_hour}:00 (均值 {cat_hour_view.max():,.0f}, n={len(cat_df)})")

    print("\n解读: 如果各分区最佳发布时间不一致，说明'整体最佳时间'")
    print("很可能是混淆变量（分区）导致的伪相关，而非发布时间本身的因果效应。")


def hot_vs_normal_comparison(df):
    """实验组 vs 对照组对比（验证幸存者偏差的影响）"""
    print("\n" + "=" * 60)
    print("5. 实验组 vs 对照组对比（幸存者偏差验证）")
    print("=" * 60)

    if 'source' not in df.columns:
        print("数据中无 source 字段，跳过")
        return

    hot = df[df['source'] == 'hot']
    normal = df[df['source'] == 'normal']

    if len(hot) == 0 or len(normal) == 0:
        print(f"实验组 {len(hot)} 条 / 对照组 {len(normal)} 条，数据不足")
        return

    print(f"热门组(实验组): {len(hot)} 条")
    print(f"  播放量均值: {hot['view'].mean():,.0f}")
    print(f"  互动率均值: {hot['interaction_rate'].mean():.4f}")
    print(f"普通组(对照组): {len(normal)} 条")
    print(f"  播放量均值: {normal['view'].mean():,.0f}")
    print(f"  互动率均值: {normal['interaction_rate'].mean():.4f}")

    # t检验
    t_stat, p_value = stats.ttest_ind(hot['view'], normal['view'], equal_var=False)
    print(f"\nt检验: t={t_stat:.4f}, p={p_value:.4f}")
    if p_value < 0.05:
        print("结论: 热门组与对照组播放量差异显著，证明只看热门榜存在幸存者偏差。")
    else:
        print("结论: 差异不显著。")


def correlation_analysis(df):
    """相关性分析"""
    print("\n" + "=" * 60)
    print("6. 互动指标相关性分析")
    print("=" * 60)

    corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    print("与播放量的相关系数:")
    print(corr['view'].sort_values(ascending=False))

    # 计算 R²（决定系数 = 相关系数的平方）
    print("\n各指标对播放量的解释力 (R²):")
    for col in ['danmaku', 'reply', 'favorite', 'coin', 'like']:
        r = corr['view'][col]
        r2 = r ** 2
        print(f"  {col}: r={r:.4f}, R²={r2:.4f} (解释 {r2*100:.1f}% 的播放量变化)")

    print("\n注意: 相关系数仅衡量线性关系，且相关不等于因果。")


def main():
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"加载数据: {len(df)} 条\n")

    descriptive_stats(df)
    anova_duration_test(df)
    duration_effect_size(df)
    stratified_publish_hour(df)
    hot_vs_normal_comparison(df)
    correlation_analysis(df)


if __name__ == "__main__":
    main()
