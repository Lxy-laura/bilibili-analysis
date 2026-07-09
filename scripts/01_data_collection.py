import requests
import pandas as pd
import time
import random

BASE_URL = "https://api.bilibili.com"


def get_hot_ranking(page=1, page_size=20):
    url = f"{BASE_URL}/x/web-interface/ranking/v2"
    params = {"rid": 0, "type": "all", "page": page, "page_size": page_size}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        data = response.json()
        if data.get("code") == 0:
            return data["data"]["list"]
    except Exception as e:
        print(f"请求失败: {e}")
    return []


def get_video_detail(bvid):
    url = f"{BASE_URL}/x/web-interface/view"
    params = {"bvid": bvid}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, params=params, headers=headers, timeout=10)
        data = response.json()
        if data.get("code") == 0:
            return data["data"]
    except Exception as e:
        print(f"请求失败 {bvid}: {e}")
    return None


def main():
    print("开始采集数据...")
    all_videos = []

    for page in range(1, 3):
        print(f"获取第 {page} 页数据...")
        hot_list = get_hot_ranking(page=page, page_size=20)
        all_videos.extend(hot_list)
        time.sleep(random.uniform(1, 2))

    print(f"共获取 {len(all_videos)} 个视频")
    print("获取视频详情...")

    video_details = []
    for i, video in enumerate(all_videos):
        bvid = video.get("bvid")
        if not bvid:
            continue

        detail = get_video_detail(bvid)
        if detail:
            video_data = {
                "bvid": bvid,
                "title": detail.get("title", ""),
                "tid": detail.get("tid", video.get("tid", 0)),
                "tname": detail.get("tname", video.get("tname", "")),
                "duration": detail.get("duration", 0),
                "view": detail.get("stat", {}).get("view", 0),
                "danmaku": detail.get("stat", {}).get("danmaku", 0),
                "reply": detail.get("stat", {}).get("reply", 0),
                "favorite": detail.get("stat", {}).get("favorite", 0),
                "coin": detail.get("stat", {}).get("coin", 0),
                "share": detail.get("stat", {}).get("share", 0),
                "like": detail.get("stat", {}).get("like", 0),
                "author": detail.get("owner", {}).get("name", ""),
                "pubdate": detail.get("pubdate", video.get("pubdate", 0)),
            }
            video_details.append(video_data)

        if (i + 1) % 5 == 0:
            print(f"已完成 {i + 1}/{len(all_videos)}")

        time.sleep(random.uniform(0.5, 1))

    df = pd.DataFrame(video_details)
    df.to_csv("../data/bilibili_hot_videos.csv", index=False, encoding="utf-8-sig")
    print(f"数据保存完成！共 {len(df)} 条")
    print(df[["title", "tname", "view", "duration"]].head())


if __name__ == "__main__":
    main()