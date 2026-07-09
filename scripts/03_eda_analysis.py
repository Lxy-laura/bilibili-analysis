import pandas as pd


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    print("=" * 50)
    print("分析1：时长与播放量关系")
    print("=" * 50)
    duration_view = df.groupby('duration_interval')['view'].mean().sort_values(ascending=False)
    print(duration_view)
    print(f"播放量最高的时长区间: {duration_view.idxmax()}")

    print("\n" + "=" * 50)
    print("分析2：分区播放量排名")
    print("=" * 50)
    category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(10)
    print(category_view)

    print("\n" + "=" * 50)
    print("分析3：发布时间分析")
    print("=" * 50)
    hour_view = df.groupby('publish_hour')['view'].mean()
    print(f"最佳发布时间: {hour_view.idxmax()}:00")

    day_view = df.groupby('publish_dayofweek')['view'].mean()
    print(f"最佳发布星期: {day_view.idxmax()}")

    print("\n" + "=" * 50)
    print("分析4：互动指标相关性")
    print("=" * 50)
    corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    print(corr['view'].sort_values(ascending=False))

    print("\n" + "=" * 50)
    print("分析5：弹幕密度与互动率")
    print("=" * 50)
    df['density_group'] = pd.cut(df['danmaku_density'], bins=[0, 15, 30, 50, float('inf')],
                                 labels=['低', '中', '高', '极高'])
    density_stats = df.groupby('density_group')['interaction_rate'].mean()
    print(density_stats)


if __name__ == "__main__":
    main()