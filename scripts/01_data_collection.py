"""
数据采集模块
功能：
  1. 采集B站热门排行榜视频（热门组，实验组）
  2. 按分区采集最新发布视频（普通组，对照组）—— 解决幸存者偏差
  3. 支持多分区轮询采集，扩大样本量
  4. 请求间隔随机化，避免触发反爬
设计要点：
  - 对照组的意义：热门榜视频本身就是"成功者"，只有加入普通视频作为对照，
    才能研究"什么样的视频更容易火"这个问题。
"""
import requests
import pandas as pd
import time
import random
import os
import json

BASE_URL = "https://api.bilibili.com"

# 需要采集的分区 rid 列表（覆盖主流分区，扩大样本多样性）
# rid=0 表示全站综合榜
TARGET_RIDS = [0, 1, 3, 4, 5, 36, 188, 211, 119, 129]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.bilibili.com",
}


def get_hot_ranking(rid=0, page=1, page_size=50):
    """获取热门排行榜视频（实验组：热门视频）"""
    url = f"{BASE_URL}/x/web-interface/ranking/v2"
    params = {"rid": rid, "type": "all"}
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        data = response.json()
        if data.get("code") == 0:
            return data["data"]["list"]
    except Exception as e:
        print(f"请求排行榜失败(rid={rid}): {e}")
    return []


def get_region_new(rid=1, ps=30):
    """获取分区最新发布视频（对照组：普通视频）
    这是解决幸存者偏差的关键——这些视频没有经过"热门筛选"，
    包含了大量播放量普通的视频，可以作为对照组。
    """
    url = f"{BASE_URL}/x/web-interface/dynamic/region"
    params = {"rid": rid, "ps": ps}
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        data = response.json()
        if data.get("code") == 0:
            # 分区接口返回结构在 data.archives
            return data.get("data", {}).get("archives", [])
    except Exception as e:
        print(f"请求分区最新失败(rid={rid}): {e}")
    return []


def get_video_detail(bvid):
    """获取视频详情（播放量、互动数据等）"""
    url = f"{BASE_URL}/x/web-interface/view"
    params = {"bvid": bvid}
    try:
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        data = response.json()
        if data.get("code") == 0:
            return data["data"]
    except Exception as e:
        print(f"请求详情失败 {bvid}: {e}")
    return None


def extract_video_data(detail, source="hot"):
    """从详情中提取标准化字段
    source: 'hot'=热门组(实验组), 'normal'=普通组(对照组)
    """
    stat = detail.get("stat", {}) or {}
    owner = detail.get("owner", {}) or {}
    return {
        "bvid": detail.get("bvid", ""),
        "title": detail.get("title", ""),
        "tid": detail.get("tid", 0),
        "tname": detail.get("tname", ""),
        "duration": detail.get("duration", 0),
        "view": stat.get("view", 0),
        "danmaku": stat.get("danmaku", 0),
        "reply": stat.get("reply", 0),
        "favorite": stat.get("favorite", 0),
        "coin": stat.get("coin", 0),
        "share": stat.get("share", 0),
        "like": stat.get("like", 0),
        "author": owner.get("name", ""),
        "pubdate": detail.get("pubdate", 0),
        "source": source,  # 标记数据来源，用于后续区分实验组/对照组
    }


def collect_hot_videos():
    """采集热门排行榜视频（实验组）"""
    print("=" * 50)
    print("阶段1: 采集热门排行榜视频（实验组）")
    print("=" * 50)
    hot_videos = []
    seen_bvids = set()  # 用于去重，避免同一视频在不同分区榜重复

    for rid in TARGET_RIDS:
        print(f"采集 rid={rid} 排行榜...")
        video_list = get_hot_ranking(rid=rid)
        print(f"  获得 {len(video_list)} 个视频")

        for video in video_list:
            bvid = video.get("bvid")
            if not bvid or bvid in seen_bvids:
                continue
            seen_bvids.add(bvid)

            detail = get_video_detail(bvid)
            if detail:
                hot_videos.append(extract_video_data(detail, source="hot"))

            time.sleep(random.uniform(0.3, 0.8))  # 随机间隔，避免反爬

        time.sleep(random.uniform(1, 2))

    print(f"实验组（热门）采集完成: {len(hot_videos)} 条")
    return hot_videos


def collect_normal_videos():
    """采集普通视频（对照组）—— 解决幸存者偏差的关键"""
    print("\n" + "=" * 50)
    print("阶段2: 采集分区最新视频（对照组）")
    print("=" * 50)
    normal_videos = []
    seen_bvids = set()

    # 这里用各分区的 rid 采集最新视频
    region_rids = [1, 3, 4, 5, 36, 188, 211, 119, 129]
    for rid in region_rids:
        print(f"采集 rid={rid} 最新视频...")
        video_list = get_region_new(rid=rid, ps=30)
        print(f"  获得 {len(video_list)} 个视频")

        for video in video_list:
            bvid = video.get("bvid")
            if not bvid or bvid in seen_bvids:
                continue
            seen_bvids.add(bvid)

            detail = get_video_detail(bvid)
            if detail:
                normal_videos.append(extract_video_data(detail, source="normal"))

            time.sleep(random.uniform(0.3, 0.8))

        time.sleep(random.uniform(1, 2))

    print(f"对照组（普通）采集完成: {len(normal_videos)} 条")
    return normal_videos


def main():
    print("开始采集数据...\n")

    hot_videos = collect_hot_videos()
    normal_videos = collect_normal_videos()

    all_videos = hot_videos + normal_videos
    print(f"\n总采集量: {len(all_videos)} 条 (热门 {len(hot_videos)} + 普通 {len(normal_videos)})")

    # 确保目录存在
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)

    df = pd.DataFrame(all_videos)
    output_path = os.path.join(data_dir, "bilibili_hot_videos.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"数据保存完成: {output_path}")
    print(df[["title", "tname", "view", "duration", "source"]].head())


if __name__ == "__main__":
    main()
