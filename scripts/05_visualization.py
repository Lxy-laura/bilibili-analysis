import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 使用绝对路径，避免不同运行方式导致路径找不到
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

def main():
    # 读取数据
    data_file = os.path.join(DATA_DIR, 'bilibili_hot_videos_clean.csv')
    df = pd.read_csv(data_file, encoding="utf-8-sig")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 图1：时长与播放量关系
    plt.figure(figsize=(12, 6))
    duration_view = df.groupby('duration_interval')['view'].mean().sort_values(ascending=False)
    sns.barplot(x=duration_view.index, y=duration_view.values, palette='viridis')
    plt.title('不同时长区间的平均播放量', fontsize=14)
    plt.xlabel('视频时长区间', fontsize=12)
    plt.ylabel('平均播放量', fontsize=12)
    plt.xticks(rotation=45)
    plt.ticklabel_format(style='plain', axis='y')
    for i, v in enumerate(duration_view.values):
        plt.text(i, v, f'{v:,.0f}', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'duration_view.png'), dpi=300)
    plt.close()
    print("✓ 时长与播放量关系图")

    # 图2：分区播放量排名TOP10
    plt.figure(figsize=(12, 6))
    category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(10)
    sns.barplot(x=category_view.values, y=category_view.index, palette='rocket')
    plt.title('各分区平均播放量TOP10', fontsize=14)
    plt.xlabel('平均播放量', fontsize=12)
    plt.ylabel('分区', fontsize=12)
    plt.ticklabel_format(style='plain', axis='x')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'category_view.png'), dpi=300)
    plt.close()
    print("✓ 分区播放量排名图")

    # 图3：发布时间与播放量关系
    plt.figure(figsize=(12, 6))
    hour_view = df.groupby('publish_hour')['view'].mean()
    sns.lineplot(x=hour_view.index, y=hour_view.values, marker='o', color='blue')
    plt.title('发布时间与播放量关系', fontsize=14)
    plt.xlabel('发布时间(小时)', fontsize=12)
    plt.ylabel('平均播放量', fontsize=12)
    plt.grid(True)
    plt.ticklabel_format(style='plain', axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'publish_hour.png'), dpi=300)
    plt.close()
    print("✓ 发布时间与播放量关系图")

    # 图4：互动指标相关系数热力图
    plt.figure(figsize=(10, 8))
    corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', square=True)
    plt.title('互动指标相关系数热力图', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'corr_matrix.png'), dpi=300)
    plt.close()
    print("✓ 相关系数热力图")

    # 图5：播放量分布
    plt.figure(figsize=(12, 6))
    sns.histplot(df['view'], bins=30, kde=True, color='blue')
    plt.title('播放量分布', fontsize=14)
    plt.xlabel('播放量', fontsize=12)
    plt.ylabel('视频数量', fontsize=12)
    plt.ticklabel_format(style='plain', axis='x')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'view_distribution.png'), dpi=300)
    plt.close()
    print("✓ 播放量分布图")

    # 图6：视频时长与互动率关系
    plt.figure(figsize=(12, 6))
    sns.scatterplot(x='duration_min', y='interaction_rate', data=df, alpha=0.6, color='orange')
    plt.title('视频时长与互动率关系', fontsize=14)
    plt.xlabel('时长(分钟)', fontsize=12)
    plt.ylabel('互动率', fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'duration_interaction.png'), dpi=300)
    plt.close()
    print("✓ 视频时长与互动率关系图")

    # 图7：各分区平均互动率TOP10
    plt.figure(figsize=(12, 6))
    category_interaction = df.groupby('tname')['interaction_rate'].mean().sort_values(ascending=False).head(10)
    sns.barplot(x=category_interaction.values, y=category_interaction.index, palette='viridis')
    plt.title('各分区平均互动率TOP10', fontsize=14)
    plt.xlabel('平均互动率', fontsize=12)
    plt.ylabel('分区', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'category_interaction.png'), dpi=300)
    plt.close()
    print("✓ 各分区平均互动率排名图")

    print(f"\n所有图表已保存到 {OUTPUT_DIR}")

if __name__ == "__main__":
    main()