import pandas as pd
import sqlite3


def main():
    df = pd.read_csv("../data/bilibili_hot_videos_clean.csv", encoding="utf-8-sig")

    conn = sqlite3.connect('../data/bilibili.db')
    df.to_sql('hot_videos', conn, if_exists='replace', index=False)

    print("数据已保存到数据库")

    query = "SELECT tname, COUNT(*) as count, AVG(view) as avg_view FROM hot_videos GROUP BY tname ORDER BY count DESC LIMIT 10"
    result = pd.read_sql(query, conn)
    print("\n各分区视频数量和平均播放量:")
    print(result)

    conn.close()


if __name__ == "__main__":
    main()