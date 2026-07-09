"""
自动报告生成模块 —— 升级版
功能：
  1. 生成包含统计检验结论的分析报告
  2. 明确区分"观察性发现"和"因果结论"
  3. 提供 AB测试设计方案（从关联走向因果）
  4. 列出项目局限性和改进方向
"""
import pandas as pd
import numpy as np
import os
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')


def bootstrap_ci(data, n_bootstrap=1000, ci=95):
    """Bootstrap 置信区间"""
    data = np.array(data)
    n = len(data)
    if n == 0:
        return 0, 0
    means = [np.random.choice(data, size=n, replace=True).mean()
             for _ in range(n_bootstrap)]
    return np.percentile(means, (100 - ci) / 2), np.percentile(means, 100 - (100 - ci) / 2)


def generate_ab_test_design():
    """生成AB测试设计方案
    观察性数据只能发现"关联"，不能证明"因果"。
    要证明"发布时间影响播放量"，需要设计AB测试。
    """
    return """
============================================================
AB测试设计方案（从关联走向因果）
============================================================

【背景】
观察性分析发现"凌晨1点发布的视频播放量最高"，但这可能是
混淆变量（分区）导致的伪相关。要验证因果关系，需做AB测试。

【实验设计】
1. 实验假设：发布时间对视频播放量有因果影响
2. 实验对象：同一UP主、同类型内容、相似质量的视频
3. 分组方式：
   - 实验组：在"假设最佳时间"（如凌晨1点）发布
   - 对照组：在"常规时间"（如晚上8点）发布
   - 关键：随机分配，确保两组除发布时间外其他条件一致
4. 样本量计算（统计功效分析）：
   - 设定显著性水平 α=0.05
   - 设定统计功效 1-β=0.8
   - 根据预期效应量计算所需样本量
   - 通常每组至少需要 100+ 个视频
5. 评估指标：
   - 主要指标：发布48小时内的播放量
   - 次要指标：互动率、完播率、粉丝转化率
6. 实验周期：至少2-4周，覆盖不同星期和日期
7. 注意事项：
   - 控制混杂因素：UP主粉丝量、内容质量、分区
   - 避免溢出效应：同UP主的视频不要在同一时段集中发布
   - 盲法：推荐算法不应知道视频是实验组还是对照组

【为什么观察性数据不够】
观察性数据中，发布时间和分区、UP主类型等高度相关，
无法分离各因素的独立影响。AB测试通过随机分配，
让两组在所有因素上"平均相等"，从而隔离发布时间的因果效应。

【统计功效（Power）说明】
- α（显著性水平）：犯"假阳性"错误的概率，通常设0.05
- β：犯"假阴性"错误的概率，1-β就是统计功效，通常要求≥0.8
- 效应量：你希望检测到的最小差异。差异越小，需要的样本量越大
- 样本量不足时，即使差异真实存在，也可能检测不到（功效低）
"""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")

    report = []
    report.append("=" * 60)
    report.append("B站热门视频数据分析报告（升级版）")
    report.append("—— 含统计检验与因果分析说明 ——")
    report.append("=" * 60)

    # ===== 数据概况 =====
    report.append("\n【一、数据概况】")
    report.append(f"- 视频总数: {len(df)}")
    if 'source' in df.columns:
        hot_count = (df['source'] == 'hot').sum()
        normal_count = (df['source'] == 'normal').sum()
        report.append(f"  · 热门组(实验组): {hot_count}")
        report.append(f"  · 普通组(对照组): {normal_count}")
    report.append(f"- 平均播放量: {df['view'].mean():,.0f}")
    report.append(f"- 播放量中位数: {df['view'].median():,.0f}")
    report.append(f"- 平均时长: {df['duration_min'].mean():.1f}分钟")
    report.append(f"- 覆盖分区数: {df['tname'].nunique()}")

    # ===== 核心发现（带统计检验） =====
    report.append("\n【二、核心发现（含统计检验）】")

    # 时长分析
    report.append("\n1. 视频时长与播放量")
    duration_view = df.groupby('duration_interval')['view'].agg(['mean', 'count'])
    best_duration = duration_view['mean'].idxmax()
    report.append(f"   播放量最高的时长区间: {best_duration}")
    report.append(f"   均值: {duration_view.loc[best_duration, 'mean']:,.0f}")

    # ANOVA检验
    groups = []
    for interval in df['duration_interval'].dropna().unique():
        group_data = df[df['duration_interval'] == interval]['view']
        if len(group_data) > 0:
            groups.append(group_data)
    if len(groups) >= 2:
        f_stat, p_value = stats.f_oneway(*groups)
        report.append(f"   ANOVA检验: F={f_stat:.4f}, p={p_value:.4f}")
        if p_value < 0.05:
            report.append(f"   结论: 差异显著（p<0.05），时长对播放量有影响")
        else:
            report.append(f"   结论: 差异不显著（p≥0.05），可能是随机波动")

    # 置信区间
    best_data = df[df['duration_interval'] == best_duration]['view']
    if len(best_data) >= 5:
        lower, upper = bootstrap_ci(best_data)
        report.append(f"   95%置信区间: [{lower:,.0f}, {upper:,.0f}]")

    # 分区分析
    report.append("\n2. 分区播放量排名")
    category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(5)
    report.append(f"   流量最高的分区: {category_view.index[0]}")
    report.append(f"   均值: {category_view.iloc[0]:,.0f}")

    # 发布时间（带分层分析说明）
    report.append("\n3. 发布时间分析")
    hour_view = df.groupby('publish_hour')['view'].mean()
    best_hour = hour_view.idxmax()
    report.append(f"   整体最佳发布时间: {best_hour}:00")
    report.append(f"   ⚠️ 注意: 此结论可能受混淆变量（分区）影响")
    report.append(f"   建议: 参见分层分析结果，需AB测试验证因果关系")

    # ===== 相关性分析 =====
    report.append("\n【三、互动指标相关性】")
    corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    report.append("与播放量的相关系数及解释力(R²):")
    for col in ['danmaku', 'reply', 'favorite', 'coin', 'like']:
        r = corr['view'][col]
        r2 = r ** 2
        report.append(f"   {col}: r={r:.4f}, R²={r2:.4f} (解释{r2*100:.1f}%变异)")
    report.append("   ⚠️ 相关不等于因果，且均为中等偏弱相关")

    # ===== 幸存者偏差说明 =====
    if 'source' in df.columns:
        hot = df[df['source'] == 'hot']
        normal = df[df['source'] == 'normal']
        if len(hot) > 0 and len(normal) > 0:
            report.append("\n【四、幸存者偏差验证】")
            report.append(f"   热门组播放量均值: {hot['view'].mean():,.0f}")
            report.append(f"   普通组播放量均值: {normal['view'].mean():,.0f}")
            t_stat, p_value = stats.ttest_ind(hot['view'], normal['view'], equal_var=False)
            report.append(f"   t检验: t={t_stat:.4f}, p={p_value:.4f}")
            report.append("   说明: 仅分析热门榜存在幸存者偏差，已引入对照组")

    # ===== 模型说明 =====
    report.append("\n【五、爆款预测模型说明】")
    report.append("   特征: 仅使用先验特征（时长、发布时间、分区、标题长度）")
    report.append("   已删除后验特征（收藏/投币/分享等），避免数据泄漏")
    report.append("   评估: 5折交叉验证 + ROC-AUC + 混淆矩阵 + 时序分割")

    # ===== 局限性 =====
    report.append("\n【六、项目局限性】")
    report.append("   1. 样本量有限，结论需更大样本验证")
    report.append("   2. 观察性数据只能发现关联，不能证明因果")
    report.append("   3. SnowNLP情感分析基于电商评论，对视频标题准确度有限")
    report.append("   4. 未考虑UP主粉丝量、内容质量等重要因素")
    report.append("   5. 单次采集，未覆盖时间趋势变化")

    # ===== AB测试设计 =====
    report.append(generate_ab_test_design())

    # 写入文件
    report_text = "\n".join(report)
    output_file = os.path.join(OUTPUT_DIR, "analysis_report.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"报告已生成: {output_file}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
