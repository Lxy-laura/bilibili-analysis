import pandas as pd


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    report = []
    report.append("=" * 60)
    report.append("B站热门视频数据分析报告")
    report.append("=" * 60)

    report.append(f"\n数据概况:")
    report.append(f"- 视频总数: {len(df)}")
    report.append(f"- 平均播放量: {df['view'].mean():,.0f}")
    report.append(f"- 平均时长: {df['duration_min'].mean():.1f}分钟")

    report.append(f"\n核心发现:")
    duration_view = df.groupby('duration_interval')['view'].mean().sort_values(ascending=False)
    report.append(f"1. 最佳视频时长: {duration_view.idxmax()} (平均播放量: {duration_view.max():,.0f})")

    category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(5)
    report.append(f"2. 流量最高的分区: {category_view.index[0]} (平均播放量: {category_view.iloc[0]:,.0f})")

    hour_view = df.groupby('publish_hour')['view'].mean()
    report.append(f"3. 最佳发布时间: {hour_view.idxmax()}:00")

    report.append(f"\n互动指标相关性:")
    corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    report.append(f"收藏与播放量相关性最高: {corr['view']['favorite']:.2f}")
    report.append(f"弹幕与播放量相关性: {corr['view']['danmaku']:.2f}")

    with open("../output/analysis_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    print("报告已生成！路径: ../output/analysis_report.txt")
    print("\n" + "\n".join(report))


if __name__ == "__main__":
    main()