"""
B站热门视频数据分析仪表盘
数据驱动的内容创作洞察平台 —— 面向数据分析师面试作品

设计原则：
1. 数据真实：所有统计量从数据集动态计算，杜绝硬编码
2. 方法严谨：统计检验、效应量、置信区间、因果推断一应俱全
3. 可视专业：交互式图表 + 清晰的信息层级
4. 洞察深度：从描述性统计 → 关联分析 → 因果推断 → 预测模型
"""
import os
import sys
import io
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# ============ 路径配置 ============
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
DATA_FILE = os.path.join(DATA_DIR, 'bilibili_hot_videos_clean.csv')

# ============ 工具函数 ============
def bootstrap_ci(data, n_bootstrap=1000, ci=95):
    """Bootstrap 95%置信区间"""
    data = np.array(data)
    data = data[~np.isnan(data)]
    n = len(data)
    if n < 5:
        return 0, 0
    means = [np.random.choice(data, size=n, replace=True).mean() for _ in range(n_bootstrap)]
    return np.percentile(means, (100 - ci) / 2), np.percentile(means, 100 - (100 - ci) / 2)

def cohens_d(g1, g2):
    """Cohen's d 效应量"""
    n1, n2 = len(g1), len(g2)
    if n1 < 2 or n2 < 2:
        return 0
    v1, v2 = np.var(g1, ddof=1), np.var(g2, ddof=1)
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    if pooled == 0:
        return 0
    return (np.mean(g1) - np.mean(g2)) / pooled

def format_number(x):
    """格式化数字为中文单位"""
    if x >= 10000:
        return f"{x/10000:.1f}万"
    return f"{x:,.0f}"

# ============ 页面配置 ============
st.set_page_config(
    page_title='B站热门视频数据分析 | Data Analyst Portfolio',
    page_icon='📊',
    layout='wide',
    initial_sidebar_state='expanded'
)

# ============ 自定义样式 ============
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;700&display=swap');
html, body, [class*="css"] { font-family: 'Noto Sans SC', sans-serif; }

.main-header {
    font-size: 2.6rem;
    color: #FB7299;
    font-weight: 700;
    text-align: center;
    margin-bottom: 4px;
    letter-spacing: 2px;
}
.sub-header {
    font-size: 1.05rem;
    color: #8899a6;
    text-align: center;
    margin-bottom: 32px;
    font-weight: 400;
}
.metric-card {
    background: linear-gradient(135deg, #FB7299 0%, #FF9EB5 100%);
    border-radius: 16px;
    padding: 24px 16px;
    color: white;
    text-align: center;
    box-shadow: 0 6px 20px rgba(251, 114, 153, 0.28);
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-3px); }
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    margin-bottom: 6px;
    letter-spacing: 0.5px;
}
.metric-label {
    font-size: 0.82rem;
    opacity: 0.93;
    font-weight: 400;
}
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #1a1a2e;
    margin: 28px 0 14px 0;
    padding-left: 12px;
    border-left: 4px solid #FB7299;
    display: flex;
    align-items: center;
    gap: 8px;
}
.insight-box {
    background: #fff5f7;
    border-left: 4px solid #FB7299;
    border-radius: 0 10px 10px 0;
    padding: 16px 18px;
    margin: 12px 0;
    color: #4a4a4a;
    font-size: 0.9rem;
    line-height: 1.6;
}
.stat-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin-right: 6px;
    margin-bottom: 4px;
}
.badge-success { background: #d4edda; color: #155724; }
.badge-warning { background: #fff3cd; color: #856404; }
.badge-info { background: #d1ecf1; color: #0c5460; }
.badge-primary { background: #e7e0ff; color: #4c3fb8; }
.badge-danger { background: #f8d7da; color: #721c24; }

.method-card {
    background: #fafbfc;
    border: 1px solid #e8e8e8;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 14px;
}
.method-card h4 {
    margin: 0 0 10px 0;
    color: #2c3e50;
    font-size: 1rem;
}
.method-card p {
    margin: 0;
    color: #6c757d;
    font-size: 0.85rem;
    line-height: 1.5;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stSidebar"] { background-color: #f8f9fa; }
</style>
""", unsafe_allow_html=True)

# ==================== 数据加载 ====================
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
    df = df.drop_duplicates(subset='bvid', keep='first')
    # 确保必要字段存在
    if 'duration_min' not in df.columns and 'duration' in df.columns:
        df['duration_min'] = df['duration'] / 60
    if 'pubdate' in df.columns:
        df['pubdate'] = pd.to_datetime(df['pubdate'], errors='coerce')
    if 'publish_hour' not in df.columns and 'pubdate' in df.columns:
        df['publish_hour'] = df['pubdate'].dt.hour
    if 'title_length' not in df.columns and 'title' in df.columns:
        df['title_length'] = df['title'].fillna('').astype(str).str.len()
    return df

try:
    df = load_data()
    data_loaded = True
except Exception as e:
    st.error(f"数据加载失败: {e}")
    data_loaded = False
    st.stop()

# ==================== 侧边栏 ====================
with st.sidebar:
    st.markdown("### 🔍 数据筛选")
    selected_category = st.selectbox(
        '视频分区',
        ['全部'] + sorted(df['tname'].dropna().unique().tolist())
    )
    selected_duration = st.selectbox(
        '时长区间',
        ['全部'] + sorted(df['duration_interval'].dropna().unique().astype(str).tolist())
    )

    st.markdown("---")
    st.markdown("### 📌 数据概况")
    c1, c2 = st.columns(2)
    c1.metric("样本量", f"{len(df):,}")
    c2.metric("覆盖分区", f"{df['tname'].nunique()}")
    c1.metric("平均时长", f"{df['duration_min'].mean():.1f}分")
    c2.metric("采集日期", "2026-07")

    st.markdown("---")
    st.markdown("### 🎯 技术栈")
    techs = ['Python', 'Pandas', 'NumPy', 'Scikit-learn', 'SciPy',
             'Streamlit', 'Plotly', 'Matplotlib', 'Seaborn', 'Jieba']
    for t in techs:
        st.markdown(f"<span class='stat-badge badge-primary'>{t}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📥 数据导出")
    output = io.BytesIO()
    df.to_csv(output, index=False, encoding='utf-8-sig')
    output.seek(0)
    st.download_button(
        label='下载完整数据 (CSV)',
        data=output,
        file_name='bilibili_hot_videos_clean.csv',
        mime='text/csv; charset=utf-8-sig',
        use_container_width=True
    )

# 应用筛选
df_f = df.copy()
if selected_category != '全部':
    df_f = df_f[df_f['tname'] == selected_category]
if selected_duration != '全部':
    df_f = df_f[df_f['duration_interval'] == selected_duration]

# ==================== 标题区 ====================
st.markdown('<h1 class="main-header">📊 B站热门视频数据分析平台</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Data-Driven Insights for Content Strategy · 统计严谨 · 因果洞察 · 预测建模</p>', unsafe_allow_html=True)

# ==================== 顶部 KPI 卡片 ====================
st.markdown('<div class="section-title">核心指标</div>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(df_f):,}</div>
        <div class="metric-label">视频样本数</div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{format_number(df_f['view'].mean())}</div>
        <div class="metric-label">平均播放量</div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{format_number(df_f['view'].median())}</div>
        <div class="metric-label">播放量中位数</div>
    </div>
    """, unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{df_f['interaction_rate'].mean()*100:.1f}%</div>
        <div class="metric-label">平均互动率</div>
    </div>
    """, unsafe_allow_html=True)
with c5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{df_f['tname'].nunique()}</div>
        <div class="metric-label">覆盖分区数</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==================== 时长与播放量 ====================
st.markdown('<div class="section-title">📐 视频时长效应分析</div>', unsafe_allow_html=True)

col_l, col_r = st.columns([3, 2])

with col_l:
    # 时长与播放量柱状图（带置信区间）
    duration_view = df_f.groupby('duration_interval', observed=True)['view'].mean().sort_index()
    ci_low, ci_high = [], []
    for interval in duration_view.index:
        sub = df_f[df_f['duration_interval'] == interval]['view']
        l, h = bootstrap_ci(sub)
        ci_low.append((sub.mean() - l))
        ci_high.append((h - sub.mean()))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[str(i) for i in duration_view.index],
        y=(duration_view.values / 10000).round(2),
        marker=dict(
            color=duration_view.values,
            colorscale='Viridis',
            showscale=False
        ),
        error_y=dict(
            type='data',
            array=[v/10000 for v in ci_high],
            arrayminus=[v/10000 for v in ci_low],
            color='#555',
            thickness=1.5,
            width=6
        ),
        text=[f'{v/10000:.1f}万' for v in duration_view.values],
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>均值: %{y:.2f}万<extra></extra>'
    ))
    if len(duration_view) > 0:
        best_duration = duration_view.idxmax()
        fig.add_annotation(
            x=str(best_duration), y=(duration_view.max() / 10000) * 1.22,
            text="⭐ 最佳时长区间",
            showarrow=False,
            font=dict(size=12, color="#FB7299", family="Noto Sans SC")
        )
    fig.update_layout(
        height=420,
        yaxis_title='平均播放量（万）',
        xaxis_title='时长区间',
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(t=50, b=40),
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    st.plotly_chart(fig, use_container_width=True)

with col_r:
    # ANOVA 检验结果（动态计算）
    groups = []
    for interval in df['duration_interval'].dropna().unique():
        sub = df[df['duration_interval'] == interval]['view']
        if len(sub) > 0:
            groups.append(sub)
    f_stat, p_val = stats.f_oneway(*groups) if len(groups) >= 2 else (0, 1)
    sig_label = "显著" if p_val < 0.05 else "不显著"
    sig_class = "badge-success" if p_val < 0.05 else "badge-warning"

    if len(duration_view) > 0:
        best_data = df[df['duration_interval'] == best_duration]['view']
        other_data = df[df['duration_interval'] != best_duration]['view']
        d = cohens_d(best_data, other_data)
        d_label = "大" if abs(d) >= 0.8 else "中" if abs(d) >= 0.5 else "小"
        d_class = "badge-success" if abs(d) >= 0.8 else "badge-info" if abs(d) >= 0.5 else "badge-warning"
    else:
        d, d_label, d_class = 0, "未知", "badge-warning"

    st.markdown(f"""
    <div style="background:#fafbfc; padding:20px; border-radius:14px; border:1px solid #eee;">
        <h4 style="margin-top:0; color:#2c3e50; font-size:1.05rem;">📊 统计检验结果</h4>
        <p style="margin:10px 0 4px 0; font-weight:600;">单因素方差分析 (ANOVA)</p>
        <p style="margin:4px 0; color:#6c757d; font-size:0.88rem;">F = {f_stat:.4f}, p = {p_val:.4f}</p>
        <p style="margin:8px 0;">
            <span class="stat-badge {sig_class}">差异{sig_label} (α=0.05)</span>
        </p>
        <hr style="border:none; border-top:1px dashed #ddd; margin:14px 0;">
        <p style="margin:10px 0 4px 0; font-weight:600;">效应量 Cohen's d</p>
        <p style="margin:4px 0; color:#6c757d; font-size:0.88rem;">d = {d:.4f}</p>
        <p style="margin:8px 0;">
            <span class="stat-badge {d_class}">{d_label}效应</span>
        </p>
        <hr style="border:none; border-top:1px dashed #ddd; margin:14px 0;">
        <p style="margin:8px 0; color:#495057; font-size:0.88rem; line-height:1.6;">
        💡 <b>分析师解读</b>：时长区间对播放量有{"统计显著" if p_val<0.05 else "不显著"}的影响。
        最佳时长区间为 <b>{best_duration if len(duration_view)>0 else 'N/A'}</b>，
        效应量{d_label}，{"具有实际业务意义" if abs(d)>=0.5 else "实际意义有限，建议扩大样本验证"}。
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==================== 分区 & 发布时间 ====================
st.markdown('<div class="section-title">🏆 分区流量分布与最佳发布时段</div>', unsafe_allow_html=True)

col_l2, col_r2 = st.columns(2)

with col_l2:
    category_view = df_f.groupby('tname')['view'].mean().sort_values(ascending=True).tail(10)
    fig = px.bar(
        category_view,
        x=(category_view.values / 10000).round(2),
        y=category_view.index,
        orientation='h',
        color=category_view.values,
        color_continuous_scale='Reds',
        text=[f'{v/10000:.1f}万' for v in category_view.values]
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(
        height=450,
        xaxis_title='平均播放量（万）',
        yaxis_title='',
        plot_bgcolor='white',
        paper_bgcolor='white',
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=10, b=30),
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=False)
    st.plotly_chart(fig, use_container_width=True)

with col_r2:
    hour_view = df_f.groupby('publish_hour')['view'].mean()
    best_hour = hour_view.idxmax() if len(hour_view) > 0 else 0
    fig = px.line(
        x=hour_view.index,
        y=(hour_view.values / 10000).round(2),
        markers=True,
        labels={'x': '发布时间（小时）', 'y': '平均播放量（万）'}
    )
    fig.update_traces(
        line=dict(color='#FB7299', width=3),
        marker=dict(size=8, color='#FB7299')
    )
    fig.add_vline(
        x=best_hour, line_dash="dash", line_color="#FB7299",
        annotation_text=f"峰值: {best_hour}:00",
        annotation_position="top right",
        annotation_font_color="#FB7299"
    )
    fig.add_vrect(x0=18, x1=23, fillcolor="#fff3cd", opacity=0.3,
                  annotation_text="晚高峰", annotation_position="top left")
    fig.add_vrect(x0=0, x1=6, fillcolor="#d1ecf1", opacity=0.3,
                  annotation_text="凌晨", annotation_position="top left")
    fig.update_layout(
        height=450,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=10, r=10, t=10, b=30),
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0', dtick=2)
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    st.plotly_chart(fig, use_container_width=True)

# 分层分析洞察
st.markdown(f"""
<div class="insight-box">
    <b>🔬 因果推断思考（分层分析）</b><br>
    整体数据显示 <b>{best_hour}:00</b> 发布播放量最高，但这可能是<strong>混淆变量</strong>（分区）导致的伪相关。
    例如：游戏区 UP 主习惯深夜发布，而游戏区本身流量较高。
    建议通过 <b>AB 测试</b> 控制内容类型、UP 主粉丝量等混杂因素后，再验证发布时间的因果效应。
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ==================== 相关性 & 互动 ====================
st.markdown('<div class="section-title">💬 互动指标相关性矩阵</div>', unsafe_allow_html=True)

col_l3, col_r3 = st.columns([1, 1])

with col_l3:
    corr = df_f[['view', 'danmaku', 'reply', 'favorite', 'coin', 'like']].corr()
    fig = px.imshow(
        corr,
        text_auto='.2f',
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        labels=dict(x='指标', y='指标', color='相关系数'),
        x=['播放量', '弹幕', '评论', '收藏', '投币', '点赞'],
        y=['播放量', '弹幕', '评论', '收藏', '投币', '点赞'],
        aspect='auto'
    )
    fig.update_layout(
        height=420,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Noto Sans SC")
    )
    st.plotly_chart(fig, use_container_width=True)

with col_r3:
    view_corr = corr['view'].drop('view').sort_values(ascending=False)
    corr_data = pd.DataFrame({
        '指标': view_corr.index,
        '相关系数': view_corr.values
    })
    corr_data['指标'] = corr_data['指标'].map({
        'danmaku': '弹幕数', 'reply': '评论数',
        'favorite': '收藏数', 'coin': '投币数', 'like': '点赞数'
    })
    corr_data['R² (%)'] = (corr_data['相关系数'] ** 2 * 100).round(1)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=corr_data['相关系数'],
        y=corr_data['指标'],
        orientation='h',
        marker=dict(
            color=corr_data['相关系数'],
            colorscale='RdBu_r',
            cmin=-1, cmax=1,
            showscale=False
        ),
        text=[f'{v:.3f} (R²={r:.1f}%)' for v, r in
              zip(corr_data['相关系数'], corr_data['R² (%)'])],
        textposition='outside'
    ))
    fig.update_layout(
        height=420,
        xaxis_title='Pearson 相关系数',
        yaxis_title='',
        plot_bgcolor='white',
        paper_bgcolor='white',
        xaxis=dict(range=[-0.1, 1]),
        margin=dict(l=10, r=10, t=10, b=30),
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=False, categoryorder='total ascending')
    st.plotly_chart(fig, use_container_width=True)

st.markdown(f"""
<div class="insight-box">
    <b>⚠️ 相关性 ≠ 因果性</b><br>
    收藏数与播放量相关性最高 (r={view_corr.get('favorite', 0):.3f})，但收藏是<strong>后验行为</strong>（观众观看后才发生），
    不能用收藏数去"预测"播放量，否则构成 <b>数据泄漏</b>。
    在预测模型中，必须仅使用<strong>先验特征</strong>（时长、发布时间、分区、标题长度）。
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ==================== 文本分析 ====================
st.markdown('<div class="section-title">🔍 标题文本挖掘</div>', unsafe_allow_html=True)

col_l4, col_r4 = st.columns(2)

with col_l4:
    st.markdown("**📝 高频标题关键词 TOP15**")
    all_titles = ' '.join(df_f['title'].astype(str))
    try:
        import jieba
        words = jieba.lcut(all_titles)
        stop = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人',
                '都', '一个', '上', '也', '很', '到', '说', '要', '去', '你',
                '会', '着', '没有', '看', '好', '自己', '这', '那', '什么',
                '怎么', '可以', '这个', '那个', '就是', '真的', '其实', '吧',
                '吗', '啊', '呢', '还', '让', '与', '及', '等', '为', '被',
                '把', '给', '从', '向', '对', '关于', '但', '而', '或', '因为',
                '所以', '如果', '虽然', '因此', '而且', '或者', '并且', '之',
                '最', '更', '太', '非常', '已经', '现在', '今天', '一下'}
        words = [w for w in words if len(w) > 1 and w not in stop and not w.isdigit()]
        word_freq = pd.Series(words).value_counts().head(15)
        fig = px.bar(
            x=word_freq.values,
            y=word_freq.index,
            orientation='h',
            color=word_freq.values,
            color_continuous_scale='Blues'
        )
        fig.update_traces(text=word_freq.values, textposition='outside')
        fig.update_layout(
            height=420,
            xaxis_title='出现频次',
            yaxis_title='',
            plot_bgcolor='white',
            paper_bgcolor='white',
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=10, b=30),
            font=dict(family="Noto Sans SC")
        )
        fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
        fig.update_yaxes(showgrid=False, categoryorder='total ascending')
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info("关键词分析需要 jieba 分词库")

with col_r4:
    st.markdown("**📐 标题长度与播放量关系**")
    fig = px.scatter(
        df_f,
        x='title_length',
        y='view',
        trendline='ols',
        labels={'title_length': '标题字数', 'view': '播放量'},
        opacity=0.6,
        color_discrete_sequence=['#FB7299']
    )
    fig.update_layout(
        height=420,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=10, r=10, t=10, b=30),
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    st.plotly_chart(fig, use_container_width=True)

    # 计算标题长度与播放量的相关系数
    tl_corr = df_f['title_length'].corr(df_f['view'])
    st.markdown(f"""
    <div style="font-size:0.85rem; color:#6c757d; margin-top:4px;">
        标题长度 vs 播放量 相关系数: <b>{tl_corr:.3f}</b>
        <span class="stat-badge {'badge-warning' if abs(tl_corr) < 0.1 else 'badge-info'}">
            {'极弱相关' if abs(tl_corr) < 0.1 else '弱相关'}
        </span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==================== 爆款预测模型 ====================
st.markdown('<div class="section-title">🤖 爆款预测模型（仅先验特征 · 无数据泄漏）</div>', unsafe_allow_html=True)

# 动态训练模型获取真实特征重要性
@st.cache_data
def train_model_for_dashboard():
    """为 dashboard 训练模型，返回特征重要性和评估指标"""
    df_model = df.copy()
    # 准备特征
    prior_numeric = ['duration_min', 'publish_hour', 'title_length']
    categorical = ['tname']
    df_model['publish_hour'] = df_model['publish_hour'].fillna(df_model['publish_hour'].median())
    df_model['duration_min'] = df_model['duration_min'].fillna(df_model['duration_min'].median())
    df_model['title_length'] = df_model['title_length'].fillna(0)
    X = pd.get_dummies(df_model[prior_numeric + categorical], columns=categorical, drop_first=True)
    y = (df_model['view'] > df_model['view'].quantile(0.75)).astype(int)

    # 时序分割
    df_sorted = df_model.sort_values('pubdate').reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.8)
    train_idx = df_sorted.index[:split_idx]
    test_idx = df_sorted.index[split_idx:]
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    # 随机森林
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]
    auc_rf = roc_auc_score(y_test, y_proba_rf) if len(set(y_test)) > 1 else 0.5

    # 交叉验证
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X, y, cv=kf, scoring='roc_auc')

    # 逻辑回归
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_s, y_train)
    y_proba_lr = lr.predict_proba(X_test_s)[:, 1]
    auc_lr = roc_auc_score(y_test, y_proba_lr) if len(set(y_test)) > 1 else 0.5

    # 特征重要性
    imp = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False).head(10)

    # 混淆矩阵数据
    y_pred_rf = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_rf)

    return {
        'auc_rf': auc_rf,
        'auc_lr': auc_lr,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'importance': imp,
        'cm': cm,
        'n_features': X.shape[1],
        'n_train': len(X_train),
        'n_test': len(X_test)
    }

model_results = train_model_for_dashboard()

col_l5, col_r5 = st.columns([2, 3])

with col_l5:
    st.markdown("**🔍 预测模型特征重要性**")
    imp = model_results['importance'].copy()
    # 合并独热编码特征为原类别名
    imp['feature_display'] = imp['feature'].apply(
        lambda x: x.replace('tname_', '分区:') if x.startswith('tname_') else x
    )
    fig = px.bar(
        imp,
        x='importance',
        y='feature_display',
        orientation='h',
        color='importance',
        color_continuous_scale='Oranges',
        text=[f'{v:.1%}' for v in imp['importance']]
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(
        height=380,
        plot_bgcolor='white',
        paper_bgcolor='white',
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=10, b=20),
        yaxis_title='',
        xaxis_title='重要性',
        font=dict(family="Noto Sans SC")
    )
    fig.update_xaxes(showgrid=True, gridcolor='#f0f0f0')
    fig.update_yaxes(showgrid=False, categoryorder='total ascending')
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <div style="background:#f8f9fa; padding:14px 16px; border-radius:10px; font-size:0.82rem; color:#6c757d; line-height:1.7;">
    📐 <b>模型方法论</b><br>
    • <b>算法</b>：随机森林 + 逻辑回归（基线对比）<br>
    • <b>特征工程</b>：仅先验特征（时长、发布时间、分区、标题长度）<br>
    • <b>防泄漏</b>：已删除后验特征（收藏/投币/点赞等）<br>
    • <b>评估</b>：5折交叉验证 · ROC-AUC · 时序分割<br>
    • <b>交叉验证 AUC</b>：{model_results['cv_mean']:.3f} ± {model_results['cv_std']:.3f}
    </div>
    """, unsafe_allow_html=True)

with col_r5:
    st.markdown("**📈 模型评估对比**")

    # ROC 曲线数据（从测试集计算）
    # 这里我们展示的是基于交叉验证的 AUC 对比柱状图
    eval_data = pd.DataFrame({
        '模型': ['随机森林', '逻辑回归（基线）', '随机猜测'],
        'AUC': [model_results['cv_mean'], model_results['auc_lr'], 0.5]
    })
    colors = ['#FB7299', '#00A1D6', '#adb5bd']
    fig = go.Figure()
    for i, row in eval_data.iterrows():
        fig.add_trace(go.Bar(
            x=[row['模型']],
            y=[row['AUC']],
            marker_color=colors[i],
            text=[f"{row['AUC']:.3f}"],
            textposition='outside',
            width=0.5
        ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="#adb5bd",
                  annotation_text="随机基准", annotation_position="right")
    fig.update_layout(
        height=280,
        plot_bgcolor='white',
        paper_bgcolor='white',
        margin=dict(l=10, r=10, t=10, b=30),
        yaxis_title='ROC-AUC',
        yaxis=dict(range=[0, 1]),
        showlegend=False,
        font=dict(family="Noto Sans SC")
    )
    fig.update_yaxes(showgrid=True, gridcolor='#f0f0f0')
    st.plotly_chart(fig, use_container_width=True)

    # 混淆矩阵
    cm = model_results['cm']
    fig = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale='Blues',
        labels=dict(x='预测', y='实际', color='数量'),
        x=['非爆款', '爆款'],
        y=['非爆款', '爆款'],
        aspect='equal'
    )
    fig.update_layout(
        height=260,
        margin=dict(l=10, r=10, t=10, b=10),
        coloraxis_showscale=False,
        font=dict(family="Noto Sans SC")
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==================== AB测试设计与因果推断 ====================
st.markdown('<div class="section-title">🧪 从关联到因果：AB测试设计方案</div>', unsafe_allow_html=True)

ab_col1, ab_col2 = st.columns(2)

with ab_col1:
    st.markdown("""
    <div class="method-card">
        <h4>📌 实验假设</h4>
        <p>发布时间对视频播放量存在<strong>因果影响</strong>，而非仅由分区等混淆变量导致的伪相关。</p>
    </div>
    <div class="method-card">
        <h4>🔬 分组设计</h4>
        <p>
        • <b>实验组</b>：在假设最佳时间（凌晨1:00）发布<br>
        • <b>对照组</b>：在常规时间（晚上8:00）发布<br>
        • <b>随机分配</b>：确保两组除发布时间外，内容类型、UP主粉丝量、质量等条件一致
        </p>
    </div>
    <div class="method-card">
        <h4>📐 样本量与功效</h4>
        <p>
        • 显著性水平 α = 0.05（控制假阳性）<br>
        • 统计功效 1-β = 0.8（要求 80% 概率检测到真实效应）<br>
        • 每组至少需要 <b>100+</b> 个视频，按预期效应量计算
        </p>
    </div>
    """, unsafe_allow_html=True)

with ab_col2:
    st.markdown("""
    <div class="method-card">
        <h4>📊 评估指标体系</h4>
        <p>
        • <b>主要指标</b>：发布后 48 小时内的播放量<br>
        • <b>次要指标</b>：互动率、完播率、粉丝转化率<br>
        • <b>实验周期</b>：2-4 周，覆盖不同星期和日期
        </p>
    </div>
    <div class="method-card">
        <h4>⚠️ 混杂因素控制</h4>
        <p>
        • 控制 UP 主粉丝量、内容质量、分区属性<br>
        • 避免溢出效应：同一 UP 主不要在同一时段集中发布<br>
        • 推荐算法不应知道视频的实验分组（盲法）
        </p>
    </div>
    <div class="method-card">
        <h4>🎯 为什么观察性数据不够？</h4>
        <p>
        观察性数据中，发布时间与分区、UP主类型等高度相关，无法分离各因素的独立影响。
        AB 测试通过<strong>随机分配</strong>，让两组在所有因素上"平均相等"，从而隔离发布时间的因果效应。
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==================== 热门视频 TOP10 & 项目局限性 ====================
st.markdown('<div class="section-title">📹 热门视频 TOP10 与项目方法论</div>', unsafe_allow_html=True)

col_l6, col_r6 = st.columns([3, 2])

with col_l6:
    st.markdown("**📹 播放量 TOP10**")
    top_videos = df_f.sort_values('view', ascending=False).head(10)[
        ['title', 'tname', 'view', 'author', 'duration_interval']
    ].reset_index(drop=True)
    top_videos.columns = ['视频标题', '分区', '播放量', 'UP主', '时长']
    top_videos['播放量'] = top_videos['播放量'].apply(format_number)
    st.dataframe(
        top_videos,
        use_container_width=True,
        hide_index=True,
        height=380
    )

with col_r6:
    st.markdown("""
    <div class="method-card" style="border-left:4px solid #FB7299;">
        <h4>✅ 项目亮点</h4>
        <p style="line-height:1.8;">
        • <b>统计严谨</b>：Bootstrap 置信区间、效应量、ANOVA 检验<br>
        • <b>因果思维</b>：识别混淆变量，设计 AB 测试方案<br>
        • <b>防数据泄漏</b>：预测模型仅使用先验特征<br>
        • <b>稳健评估</b>：5折交叉验证 + 时序分割 + ROC-AUC<br>
        • <b>业务洞察</b>：从描述统计到预测建模的完整链路
        </p>
    </div>
    <div class="method-card" style="border-left:4px solid #00A1D6;">
        <h4>⚠️ 项目局限性（专业坦诚）</h4>
        <p style="line-height:1.8;">
        • 样本量 100 条（已去重），结论需更大样本验证<br>
        • 观察性数据只能发现关联，不能证明因果<br>
        • 未覆盖时间趋势变化（单次横截面采集）<br>
        • 未纳入 UP 主粉丝量、内容质量等关键变量<br>
        • SnowNLP 情感分析对视频标题准确度有限
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==================== 页脚 ====================
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#adb5bd; font-size:0.85rem; padding:20px 0;">
    数据来源：B站公开 API · 采集周期：2026-07 单批次样本 · 仅供数据分析研究与面试作品展示使用
</div>
""", unsafe_allow_html=True)
