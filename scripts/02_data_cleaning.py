"""数据清洗模块"""
import pandas as pd
import numpy as np
import os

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
    before = len(df)
    df = df.drop_duplicates(subset='bvid', keep='first')
    after = len(df)
    print(f"去重: {before} -> {after} (删除 {before - after} 条重复)")
    return df

def handle_missing(df):
    if df['tname'].isnull().any():
        df['tname'] = df['tname'].fillna(df['tid'].map(TID_TO_TNAME))
        df['tname'] = df['tname'].fillna('其他')

    numeric_cols = ['view', 'danmaku', 'reply', 'favorite', 'coin', 'share', 'like', 'duration']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    if 'title' in df.columns:
        df['title'] = df['title'].fillna('')
    return df

def detect_outliers_iqr(series, k=1.5):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (series < lower) | (series > upper), lower, upper

def handle_outliers(df):
    view_p99 = df['view'].quantile(0.99)
    outlier_mask, lower, upper = detect_outliers_iqr(df['view'])

    print(f"\n异常值检测 (播放量):")
    print(f"  IQR 范围: [{lower:,.0f}, {upper:,.0f}]")
    print(f"  99分位数: {view_p99:,.0f}")
    print(f"  检测到 {outlier_mask.sum()} 个异常值 ({outlier_mask.sum()/len(df)*100:.1f}%)")

    df['view_original'] = df['view']
    df['view'] = df['view'].clip(upper=view_p99)
    print(f"  已对播放量做 Winsorize 截断到 99 分位数")
    return df

def safe_divide(numerator, denominator):
    return np.where(denominator > 0, numerator / denominator, 0)

def feature_engineering(df):
    df['duration_min'] = df['duration'] / 60
    df['duration_interval'] = pd.cut(
        df['duration_min'],
        bins=[0, 3, 8, 15, 30, 60, float('inf')],
        labels=['0-3分钟', '3-8分钟', '8-15分钟', '15-30分钟', '30-60分钟', '60分钟以上']
    )

    df['total_interaction'] = (df['danmaku'] + df['reply'] + df['favorite']
                                + df['coin'] + df['share'] + df['like'])
    df['interaction_rate'] = safe_divide(df['total_interaction'], df['view'])
    df['danmaku_rate'] = safe_divide(df['danmaku'], df['view'])
    df['like_rate'] = safe_divide(df['like'], df['view'])

    df['pubdate'] = pd.to_datetime(df['pubdate'], unit='s', errors='coerce')
    df['publish_hour'] = df['pubdate'].dt.hour
    df['publish_dayofweek'] = df['pubdate'].dt.dayofweek.map({
        0: '周一', 1: '周二', 2: '周三', 3: '周四',
        4: '周五', 5: '周六', 6: '周日'
    })

    df['danmaku_density'] = safe_divide(df['danmaku'], df['duration'])
    df['title_length'] = df['title'].str.len()
    return df

def main():
    data_file = os.path.join(DATA_DIR, "bilibili_hot_videos.csv")
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    print(f"原始数据: {len(df)} 条")

    df = remove_duplicates(df)
    check_missing(df, "清洗前")
    df = handle_missing(df)
    check_missing(df, "清洗后")
    df = handle_outliers(df)
    df = feature_engineering(df)

    output_file = os.path.join(DATA_DIR, "bilibili_hot_videos_clean.csv")
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    print(f"\n清洗完成！保存到 {output_file}")

    print("\n数据概况:")
    print(f"  总条数: {len(df)}")
    print(f"  热门组(实验组): {(df['source']=='hot').sum()}")
    print(f"  普通组(对照组): {(df['source']=='normal').sum()}")
    print(f"  分区数: {df['tname'].nunique()}")
    print(f"  播放量均值: {df['view'].mean():,.0f}")
    print(f"  播放量中位数: {df['view'].median():,.0f}")

if __name__ == "__main__":
    main()