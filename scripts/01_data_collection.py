"""
数据采集模块 —— 扩大样本量版
样本量估算：热门榜27分区×2页 + 对照组26分区×50条 = 约1300-1800条
"""
import requests
import pandas as pd
import time
import random
import os
import json

BASE_URL = "https://api.bilibili.com"

TARGET_RIDS = [
    0, 1, 3, 4, 5, 6, 7, 11, 15, 17,
    21, 23, 25, 31, 36, 45, 46, 47, 119, 121,
    122, 129, 138, 159, 188, 211, 216
]

HOT_PAGES = 2
NORMAL_PAGE_SIZE = 50
MAX_RETRY = 2

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com",
}

def safe_request(url, params=None, headers=None, timeout=15, retry=MAX_RETRY):
    headers = headers or HEADERS
    for attempt in range(retry + 1):
        try:
            response = requests.get(url, params=params, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            if attempt < retry:
                wait_time = random.uniform(1, 3)
                print(f"  请求失败(第{attempt+1}次), 等待{wait_time:.1f}秒后重试...")
                time.sleep(wait_time)
            else:
                print(f"  请求失败({retry+1}次后放弃): {e}")
                return None

def get_hot_ranking(rid=0, page=1):
    url = f"{BASE_URL}/x/web-interface/ranking/v2"
    params = {"rid": rid, "type": "all"}
    response = safe_request(url, params=params)
    if response:
        try:
            data = response.json()
            if data.get("code") == 0:
                return data["data"]["list"]
        except json.JSONDecodeError:
            print(f"  解析排行榜数据失败(rid={rid})")
    return []

def get_region_new(rid=1, ps=NORMAL_PAGE_SIZE):
    url = f"{BASE_URL}/x/web-interface/dynamic/region"
    params = {"rid": rid, "ps": ps}
    response = safe_request(url, params=params)
    if response:
        try:
            data = response.json()
            if data.get("code") == 0:
                return data.get("data", {}).get("archives", [])
        except json.JSONDecodeError:
            print(f"  解析分区数据失败(rid={rid})")
    return []

def get_video_detail(bvid):
    url = f"{BASE_URL}/x/web-interface/view"
    params = {"bvid": bvid}
    response = safe_request(url, params=params)
    if response:
        try:
            data = response.json()
            if data.get("code") == 0:
                return data["data"]
        except json.JSONDecodeError:
            print(f"  解析视频详情失败 {bvid}")
    return None

def extract_video_data(detail, source="hot"):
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
        "source": source,
    }

def collect_hot_videos(seen_bvids=None):
    print("=" * 50)
    print("阶段1: 采集热门排行榜视频（实验组）")
    print(f"  配置: {len(TARGET_RIDS)}个分区 × {HOT_PAGES}页")
    print("=" * 50)
    hot_videos = []
    seen_bvids = seen_bvids or set()

    for rid in TARGET_RIDS:
        for page in range(1, HOT_PAGES + 1):
            print(f"采集 rid={rid} 排行榜 第{page}页...")
            video_list = get_hot_ranking(rid=rid, page=page)
            print(f"  获得 {len(video_list)} 个视频")

            for video in video_list:
                bvid = video.get("bvid")
                if not bvid or bvid in seen_bvids:
                    continue
                seen_bvids.add(bvid)
                detail = get_video_detail(bvid)
                if detail:
                    hot_videos.append(extract_video_data(detail, source="hot"))
                time.sleep(random.uniform(0.2, 0.6))
        time.sleep(random.uniform(0.5, 1.5))

    print(f"实验组（热门）采集完成: {len(hot_videos)} 条")
    return hot_videos

def collect_normal_videos(seen_bvids=None):
    print("\n" + "=" * 50)
    print("阶段2: 采集分区最新视频（对照组）")
    print(f"  配置: {len(TARGET_RIDS)-1}个分区 × {NORMAL_PAGE_SIZE}条/分区")
    print("=" * 50)
    normal_videos = []
    seen_bvids = seen_bvids or set()

    region_rids = [rid for rid in TARGET_RIDS if rid != 0]
    for rid in region_rids:
        print(f"采集 rid={rid} 最新视频...")
        video_list = get_region_new(rid=rid, ps=NORMAL_PAGE_SIZE)
        print(f"  获得 {len(video_list)} 个视频")

        for video in video_list:
            bvid = video.get("bvid")
            if not bvid or bvid in seen_bvids:
                continue
            seen_bvids.add(bvid)
            detail = get_video_detail(bvid)
            if detail:
                normal_videos.append(extract_video_data(detail, source="normal"))
            time.sleep(random.uniform(0.2, 0.6))
        time.sleep(random.uniform(0.5, 1.5))

    print(f"对照组（普通）采集完成: {len(normal_videos)} 条")
    return normal_videos

def main():
    print("开始采集数据...\n")
    seen_bvids = set()

    hot_videos = collect_hot_videos(seen_bvids)
    normal_videos = collect_normal_videos(seen_bvids)

    all_videos = hot_videos + normal_videos
    print(f"\n{'='*60}")
    print(f"总采集量: {len(all_videos)} 条 (热门 {len(hot_videos)} + 普通 {len(normal_videos)})")
    print(f"去重后总视频数: {len(seen_bvids)}")
    print(f"{'='*60}")

    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)

    df = pd.DataFrame(all_videos)
    output_path = os.path.join(data_dir, "bilibili_hot_videos.csv")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n数据保存完成: {output_path}")
    print(df[["title", "tname", "view", "duration", "source"]].head(10))

if __name__ == "__main__":
    main()