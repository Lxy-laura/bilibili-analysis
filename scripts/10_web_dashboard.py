import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import io
import os

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def main():
    st.set_page_config(page_title='B站热门视频数据分析', layout='wide')

    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #FB7299;
        font-weight: bold;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #8E8E93;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .chart-title {
        font-size: 1.1rem;
        font-weight: bold;
        color: #333;
        margin-bottom: 15px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<h1 class="main-header">📊 B站热门视频数据分析仪表盘</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">深入洞察视频爆款特征，助力内容创作决策</p>', unsafe_allow_html=True)

    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'bilibili_hot_videos_clean.csv')

    if not os.path.exists(data_path):
        st.error(f"❌ 数据文件不存在: {data_path}")
        st.info("请先运行 02_data_cleaning.py 生成清洗后的数据")
        return

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    df = df.drop_duplicates(subset='bvid', keep='first')

    if df.empty:
        st.error("❌ 数据为空")
        return

    with st.sidebar:
        st.header('🔍 筛选条件')
        selected_category = st.selectbox('选择分区', ['全部'] + sorted(df['tname'].unique()))
        selected_duration = st.selectbox('选择时长区间', ['全部'] + sorted(df['duration_interval'].dropna().unique()))
        st.markdown('---')
        st.subheader('📌 数据概览')
        st.write(f"📝 视频总数: {len(df)}")
        st.write(f"🎬 覆盖分区: {df['tname'].nunique()}")
        st.write(f"⏱️ 平均时长: {df['duration_min'].mean():.1f}分钟")

    if selected_category != '全部':
        df = df[df['tname'] == selected_category]
    if selected_duration != '全部':
        df = df[df['duration_interval'] == selected_duration]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">📝 {}</div>
            <div class="metric-label">视频总数</div>
        </div>
        """.format(len(df)), unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">👁️ {}</div>
            <div class="metric-label">平均播放量</div>
        </div>
        """.format(f"{df['view'].mean():,.0f}"), unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">❤️ {}</div>
            <div class="metric-label">平均点赞数</div>
        </div>
        """.format(f"{df['like'].mean():,.0f}"), unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">📈 {}</div>
            <div class="metric-label">平均互动率</div>
        </div>
        """.format(f"{df['interaction_rate'].mean():.2%}"), unsafe_allow_html=True)

    st.markdown('---')

    col5, col6 = st.columns(2)

    with col5:
        st.markdown('<div class="chart-title">📊 时长与播放量关系</div>', unsafe_allow_html=True)
        duration_view = df.groupby('duration_interval')['view'].mean().sort_values(ascending=False)
        fig = px.bar(duration_view,
                     x=duration_view.index,
                     y=duration_view.values,
                     color=duration_view.values,
                     color_continuous_scale='viridis',
                     labels={'x': '时长区间', 'y': '平均播放量'},
                     title='')
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')

    with col6:
        st.markdown('<div class="chart-title">🏆 分区播放量排名TOP10</div>', unsafe_allow_html=True)
        category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False).head(10)
        fig = px.bar(category_view,
                     x=category_view.values,
                     y=category_view.index,
                     orientation='h',
                     color=category_view.values,
                     color_continuous_scale='reds',
                     labels={'x': '平均播放量', 'y': '分区'},
                     title='')
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')

    st.markdown('---')

    col7, col8 = st.columns(2)

    with col7:
        st.markdown('<div class="chart-title">📅 发布时间分布</div>', unsafe_allow_html=True)
        hour_view = df.groupby('publish_hour')['view'].mean()
        fig = px.line(hour_view,
                      x=hour_view.index,
                      y=hour_view.values,
                      markers=True,
                      labels={'x': '发布时间(小时)', 'y': '平均播放量'},
                      title='')
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')

    with col8:
        st.markdown('<div class="chart-title">💬 互动指标相关性</div>', unsafe_allow_html=True)
        corr = df[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
        fig = px.imshow(corr,
                        text_auto=True,
                        color_continuous_scale='bluered',
                        labels=dict(x='指标', y='指标', color='相关系数'),
                        x=['播放量', '弹幕', '评论', '收藏', '投币', '点赞'],
                        y=['播放量', '弹幕', '评论', '收藏', '投币', '点赞'])
        fig.update_layout(height=400)
        st.plotly_chart(fig, width='stretch')

    st.markdown('---')

    st.markdown('<div class="chart-title">✨ 核心发现与建议</div>', unsafe_allow_html=True)

    duration_view = df.groupby('duration_interval')['view'].mean().sort_values(ascending=False)
    category_view = df.groupby('tname')['view'].mean().sort_values(ascending=False)
    hour_view = df.groupby('publish_hour')['view'].mean()

    col9, col10, col11 = st.columns(3)

    with col9:
        st.info(f"""
        **🎯 最佳视频时长**

        {duration_view.idxmax()}的视频播放量最高，平均达到{f"{duration_view.max():,.0f}"}次播放。

        **建议**：根据内容类型选择合适时长，知识类内容可适当延长。
        """)

    with col10:
        st.success(f"""
        **🔥 热门分区**

        {category_view.index[0]}分区流量最高，平均播放量{f"{category_view.iloc[0]:,.0f}"}次。

        **建议**：关注热门分区趋势，寻找差异化定位机会。
        """)

    with col11:
        st.warning(f"""
        **⏰ 最佳发布时间**

        {hour_view.idxmax()}:00发布的视频效果最好。

        **建议**：根据目标用户活跃时间选择发布时段。
        """)

    st.markdown('---')

    col12, col13 = st.columns([3, 1])

    with col12:
        st.markdown('<div class="chart-title">📹 热门视频TOP10</div>', unsafe_allow_html=True)
        top_videos = df.sort_values('view', ascending=False).head(10)[['title', 'tname', 'view', 'author']]
        top_videos.columns = ['视频标题', '分区', '播放量', 'UP主']
        st.dataframe(top_videos, width='stretch')

    with col13:
        st.markdown('<div class="chart-title">📥 数据下载</div>', unsafe_allow_html=True)
        output = io.BytesIO()
        df.to_csv(output, index=False, encoding='utf-8-sig')
        output.seek(0)

        st.download_button(
            label='📤 下载数据',
            data=output,
            file_name='bilibili_hot_videos.csv',
            mime='text/csv; charset=utf-8-sig'
        )

        st.markdown('---')
        st.markdown('<div class="chart-title">🛠️ 技术栈</div>', unsafe_allow_html=True)
        tech_stack = [
            'Python', 'pandas', 'numpy', 'Streamlit',
            'matplotlib', 'seaborn', 'plotly'
        ]
        for tech in tech_stack:
            st.markdown(f"- {tech}")

if __name__ == "__main__":
    main()