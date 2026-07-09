"""
数据清洗模块
功能：
  1. 去除重复数据（按 bvid 去重）
  2. 检查并处理缺失值（统计缺失率，分区缺失值用 tid 映射填补）
  3. 检测并处理异常值（IQR 方法识别播放量极端值）
  4. 防止除零错误（interaction_rate 计算时保护）
  5. 特征工程：时长区间、互动率、弹幕密度、发布时间等
"""
import pandas as pd
import numpy as np
import os

# tid 到分区名的映射（用于填补缺失的 tname）
TID_TO_TNAME = {
    1: '动画', 3: '音乐', 4: '游戏', 5: '娱乐', 7: '生活',
    11: '舞蹈', 15: '科技', 17: '数码', 21: '日常', 23: '美食',
    25: '鬼畜', 31: '电影', 47: '搞笑', 76: '校园学习', 85: '明星',
    121: '单机游戏', 122: '网络游戏', 138: '手机游戏', 159: '知识',
    171: '英雄联盟', 172: '电子竞技', 216: '王者荣耀', 251: '综合',
    36: '知识', 119: '鬼畜', 129: '舞蹈', 188: '科技', 211: '美食',
}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def check_missing(df, name=""):
    """检查缺失值情况并打印报告"""
    print(f"\n[{name}] 缺失值检查:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({'缺失数': missing, '缺失率(%)': missing_pct})
    report = report[report['缺失数'] > 0]
    if len(report) == 0:
        print("  无缺失值")
    else:
        print(report)
    return report


def remove_duplicates(df):
    """去除重复数据
    按 bvid 去重，保留第一条。同一视频可能出现在多个分区榜，需要去重。
    """
    before = len(df)
    df = df.drop_duplicates(subset='bvid', keep='first')
    after = len(df)
    print(f"去重: {before} -> {after} (删除 {before - after} 条重复)")
    return df


def handle_missing(df):
    """处理缺失值"""
    # tname 缺失：用 tid 映射填补
    if df['tname'].isnull().any():
        df['tname'] = df['tname'].fillna(df['tid'].map(TID_TO_TNAME))
        df['tname'] = df['tname'].fillna('其他')

    # 数值列缺失：填 0（说明该指标无数据）
    numeric_cols = ['view', 'danmaku', 'reply', 'favorite', 'coin', 'share', 'like', 'duration']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # title 缺失：填空字符串
    if 'title' in df.columns:
        df['title'] = df['title'].fillna('')

    return df


def detect_outliers_iqr(series, k=1.5):
    """用 IQR 方法检测异常值
    IQR = Q3 - Q1（四分位距）
    异常值定义：小于 Q1 - k*IQR 或大于 Q3 + k*IQR
    k=1.5 是常用的标准，k=3 则更严格只识别极端值。
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper), lower, upper


def handle_outliers(df):
    """处理异常值
    策略：对播放量做 Winsorize（截断），而不是删除。
    原因：极端高播放量的视频是真实存在的爆款，删掉会丢失信息；
          但保留原值会扭曲均值，所以截断到 99 分位数。
    """
    view_p99 = df['view'].quantile(0.99)
    outlier_mask, lower, upper = detect_outliers_iqr(df['view'])

    print(f"\n异常值检测 (播放量):")
    print(f"  IQR 范围: [{lower:,.0f}, {upper:,.0f}]")
    print(f"  99分位数: {view_p99:,.0f}")
    print(f"  检测到 {outlier_mask.sum()} 个异常值 ({outlier_mask.sum()/len(df)*100:.1f}%)")

    # 截断（Winsorize）：把超过 99 分位数的值截到 99 分位数
    df['view_original'] = df['view']  # 保留原始值备用
    df['view'] = df['view'].clip(upper=view_p99)
    print(f"  已对播放量做 Winsorize 截断到 99 分位数")

    return df


def safe_divide(numerator, denominator):
    """安全除法，防止除以 0
    当分母为 0 时返回 0，避免产生 inf 或 NaN。
    """
    return np.where(denominator > 0, numerator / denominator, 0)


def feature_engineering(df):
    """特征工程"""
    # 时长（分钟）
    df['duration_min'] = df['duration'] / 60

    # 时长区间（分箱）
    df['duration_interval'] = pd.cut(
        df['duration_min'],
        bins=[0, 3, 8, 15, 30, 60, float('inf')],
        labels=['0-3分钟', '3-8分钟', '8-15分钟', '15-30分钟', '30-60分钟', '60分钟以上']
    )

    # 互动总量与互动率（用 safe_divide 防止除零）
    df['total_interaction'] = (df['danmaku'] + df['reply'] + df['favorite']
                                + df['coin'] + df['share'] + df['like'])
    df['interaction_rate'] = safe_divide(df['total_interaction'], df['view'])
    df['danmaku_rate'] = safe_divide(df['danmaku'], df['view'])
    df['like_rate'] = safe_divide(df['like'], df['view'])

    # 发布时间特征
    df['pubdate'] = pd.to_datetime(df['pubdate'], unit='s', errors='coerce')
    df['publish_hour'] = df['pubdate'].dt.hour
    df['publish_dayofweek'] = df['pubdate'].dt.dayofweek.map({
        0: '周一', 1: '周二', 2: '周三', 3: '周四',
        4: '周五', 5: '周六', 6: '周日'
    })

    # 弹幕密度（每秒弹幕数，防止除零）
    df['danmaku_density'] = safe_divide(df['danmaku'], df['duration'])

    # 标题长度
    df['title_length'] = df['title'].str.len()

    return df


def main():
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"原始数据: {len(df)} 条")

    # 1. 去重
    df = remove_duplicates(df)

    # 2. 缺失值检查与处理
    check_missing(df, "清洗前")
    df = handle_missing(df)
    check_missing(df, "清洗后")

    # 3. 异常值处理
    df = handle_outliers(df)

    # 4. 特征工程
    df = feature_engineering(df)

    # 保存
    output_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n清洗完成！保存到 {output_file}")

    # 打印数据概况
    print("\n数据概况:")
    print(f"  总条数: {len(df)}")
    print(f"  热门组(实验组): {(df['source']=='hot').sum()}")
    print(f"  普通组(对照组): {(df['source']=='normal').sum()}")
    print(f"  分区数: {df['tname'].nunique()}")
    print(f"  播放量均值: {df['view'].mean():,.0f}")
    print(f"  播放量中位数: {df['view'].median():,.0f}")


if __name__ == "__main__":
    main()
