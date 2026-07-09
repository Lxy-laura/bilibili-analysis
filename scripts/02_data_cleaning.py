import pandas as pd
import os

TID_TO_TNAME = {
    1: '动画', 3: '音乐', 4: '游戏', 5: '娱乐', 7: '生活',
    11: '舞蹈', 15: '科技', 17: '数码', 21: '日常', 23: '美食',
    25: '鬼畜', 31: '电影', 47: '搞笑', 76: '校园学习', 85: '明星',
    121: '单机游戏', 122: '网络游戏', 138: '手机游戏', 159: '知识',
    171: '英雄联盟', 172: '电子竞技', 216: '王者荣耀', 251: '综合',
}


def main():
    df = pd.read_csv("../data/bilibili_hot_videos.csv", encoding="utf-8-sig")
    print(f"原始数据: {len(df)} 条")

    df['tname'] = df['tname'].fillna(df['tid'].map(TID_TO_TNAME))
    df['tname'] = df['tname'].fillna('其他')

    df['duration_min'] = df['duration'] / 60

    df['duration_interval'] = pd.cut(
        df['duration_min'],
        bins=[0, 3, 8, 15, 30, 60, float('inf')],
        labels=['0-3分钟', '3-8分钟', '8-15分钟', '15-30分钟', '30-60分钟', '60分钟以上']
    )

    df['total_interaction'] = df['danmaku'] + df['reply'] + df['favorite'] + df['coin'] + df['share'] + df['like']
    df['interaction_rate'] = df['total_interaction'] / df['view']

    df['danmaku_rate'] = df['danmaku'] / df['view']
    df['like_rate'] = df['like'] / df['view']

    df['pubdate'] = pd.to_datetime(df['pubdate'], unit='s')
    df['publish_hour'] = df['pubdate'].dt.hour
    df['publish_dayofweek'] = df['pubdate'].dt.dayofweek.map({
        0: '周一', 1: '周二', 2: '周三', 3: '周四', 4: '周五', 5: '周六', 6: '周日'
    })

    df['danmaku_density'] = df['danmaku'] / df['duration']

    df.to_csv("../data/bilibili_hot_videos_clean.csv", index=False, encoding="utf-8-sig")
    print(f"清洗完成！保存到 ../data/bilibili_hot_videos_clean.csv")
    print(df[['title', 'tname', 'view', 'duration_min', 'interaction_rate']].head())


if __name__ == "__main__":
    main()