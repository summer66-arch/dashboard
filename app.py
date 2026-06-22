"""
中国人工智能算法提供商时空演化与产业结构监测大屏
基于2022.8—2026.5国家网信办17批备案数据
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime

# ============================================================
# 一、数据加载与预处理
# ============================================================
@st.cache_data
def load_data():
    """加载数据"""
    try:
        import os
        data_path = os.path.join(os.path.dirname(__file__), 'data', '数据可视化_补全(1).xlsx')
        df = pd.read_excel(data_path)
        df['年份'] = pd.to_datetime(df['发放日期'], format='%Y/%m/%d', errors='coerce').dt.year
        df['备案日期'] = pd.to_datetime(df['备案月份'], format='%b-%y', errors='coerce')
        df['备案年月'] = df['备案日期'].dt.to_period('M')
        return df
    except Exception as e:
        st.error(f"数据加载失败: {e}")
        return pd.DataFrame()

def extract_batch_number(batch_str):
    """提取批次数字用于排序"""
    if pd.isna(batch_str):
        return 0
    batch_str = str(batch_str)
    # 处理十一到十九
    if '十一' in batch_str:
        return 11
    if '十二' in batch_str:
        return 12
    if '十三' in batch_str:
        return 13
    if '十四' in batch_str:
        return 14
    if '十五' in batch_str:
        return 15
    if '十六' in batch_str:
        return 16
    if '十七' in batch_str:
        return 17
    if '十八' in batch_str:
        return 18
    if '十九' in batch_str:
        return 19
    # 处理一到十
    cn_map = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}
    for char in batch_str:
        if char in cn_map:
            return cn_map[char]
        if char.isdigit():
            return int(char)
    return 0

def get_province_region():
    """省份区域映射"""
    return {
        '东部': ['北京', '天津', '河北', '上海', '江苏', '浙江', '福建', '山东', '广东', '海南'],
        '中部': ['山西', '安徽', '江西', '河南', '湖北', '湖南'],
        '西部': ['内蒙古', '广西', '重庆', '四川', '贵州', '云南', '西藏', '陕西', '甘肃', '青海', '宁夏', '新疆'],
        '东北': ['辽宁', '吉林', '黑龙江']
    }

# ============================================================
# 二、全局样式配置
# ============================================================
st.set_page_config(
    page_title="AI算法备案数据大屏",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* 全局暗色背景 */
    .stApp { background-color: #0a0e17; }
    
    /* 左侧筛选栏 */
    [data-testid="stSidebar"] {
        background-color: #161b2e;
        border-right: 1px solid #2a3f5f;
    }
    
    /* 主区域 */
    .main .block-container {
        padding-top: 0rem !important;
        padding-bottom: 0rem !important;
        padding-left: 0.6rem !important;
        padding-right: 0.6rem !important;
        max-width: 100%;
    }

    /* 区块标题 */
    .section-title {
        color: #00d4ff;
        font-size: 1.1em;
        font-weight: bold;
        margin: 2px 0 4px 0 !important;
        padding-left: 12px;
        border-left: 4px solid #00d4ff;
    }

    /* 消除多列布局垂直空白 */
    div.stHorizontalBlock {
        gap: 0.1rem !important;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        align-items: stretch !important;
    }
    /* 图表上下边距清零，完全紧贴 */
    div.stPlotlyChart {
        margin-top: 0 !important;
        margin-bottom: 0.05rem !important;
    }
    /* 洞察卡片上下内边距压缩 */
    .insight-box {
        padding: 12px 16px !important;
    }
    .insight-title {
        margin-bottom: 6px !important;
    }
    /* 右侧企业滚动容器 */
    .scroll-record-box {
        height: 460px !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        padding-right: 6px;
        box-sizing: border-box;
    }
    .scroll-record-box::-webkit-scrollbar {
        width: 4px;
    }
    .scroll-record-box::-webkit-scrollbar-track {
        background: #0a0e17;
    }
    .scroll-record-box::-webkit-scrollbar-thumb {
        background: #2a3f5f;
        border-radius: 2px;
    }
    .scroll-record-box::-webkit-scrollbar-thumb:hover {
        background: #00d4ff;
    }
    .data-list {
        margin-bottom: 4px !important;
        padding: 6px 10px !important;
    }
    /* 三栏等高约束 */
    [data-testid="stHorizontalBlock"] > div {
        display: flex;
        flex-direction: column;
        height: 100%;
    }
    
    /* KPI卡片 */
    .kpi-card {
        background: linear-gradient(145deg, #1a1f35, #0d1526);
        border: 1px solid #2a3f5f;
        border-radius: 10px;
        padding: 15px 10px;
        text-align: center;
        transition: all 0.3s;
        margin-top: 0 !important;
    }
    .kpi-card:hover {
        border-color: #00d4ff;
        box-shadow: 0 0 20px rgba(0,212,255,0.2);
    }
    .kpi-number {
        font-size: 2em;
        font-weight: bold;
        color: #00d4ff;
    }
    .kpi-label {
        font-size: 0.85em;
        color: #8892b0;
        margin-top: 5px;
    }
    
    /* 图表容器 */
    .chart-container {
        background: linear-gradient(145deg, rgba(26,31,53,0.95), rgba(13,21,38,0.95));
        border: 1px solid #2a3f5f;
        border-radius: 10px;
        padding: 10px;
    }
    
    /* 文字分析区 */
    .insight-box {
        background: linear-gradient(145deg, #1a1f35, #0d1526);
        border: 1px solid #2a3f5f;
        border-radius: 10px;
        padding: 20px;
        height: 100%;
    }
    .insight-title {
        font-size: 1em;
        font-weight: bold;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid #2a3f5f;
    }
    .insight-content {
        font-size: 0.85em;
        line-height: 1.8;
        color: #ccd6f6;
    }
    .insight-content li {
        margin-bottom: 8px;
    }
    
    /* 标题栏 */
    .header-title {
        font-size: 3.2em;
        font-weight: bold;
        color: #00d4ff;
        text-align: center;
        text-shadow: 0 0 40px rgba(0,212,255,0.7), 0 0 80px rgba(0,212,255,0.4);
    }
    .header-subtitle {
        font-size: 0.85em;
        color: #8892b0;
        text-align: center;
        margin-top: 5px;
    }
    
    /* 筛选标签 */
    .filter-label {
        color: #00d4ff;
        font-weight: bold;
        font-size: 0.9em;
        margin-top: 10px;
    }
    
    /* 实时时钟 */
    .clock {
        font-size: 1.2em;
        color: #00d4ff;
        text-align: right;
        padding: 10px;
    }
    
    /* 列表项 */
    .data-list {
        background: rgba(0,212,255,0.05);
        border-left: 3px solid #00d4ff;
        padding: 10px 15px;
        margin-bottom: 8px;
        border-radius: 0 5px 5px 0;
    }
    .data-list-item {
        color: #ccd6f6;
        font-size: 0.85em;
        line-height: 1.6;
    }
    
    /* 滚动条样式 */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0a0e17; }
    ::-webkit-scrollbar-thumb { background: #2a3f5f; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #00d4ff; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 三、筛选器构建
# ============================================================
def build_sidebar_filters(df):
    """构建左侧筛选栏"""
    st.sidebar.markdown('<p style="font-size:1.5em; color:#00d4ff; font-weight:bold;">🔍 数据筛选</p>', unsafe_allow_html=True)
    st.sidebar.markdown("---")
    
    # 年份范围
    st.sidebar.markdown('<p class="filter-label">📅 年份范围</p>', unsafe_allow_html=True)
    years = sorted(df['年份'].dropna().unique().astype(int))
    if len(years) > 0:
        year_range = st.sidebar.slider(
            "选择年份范围",
            min_value=int(min(years)),
            max_value=int(max(years)),
            value=(int(min(years)), int(max(years))),
            step=1
        )
    else:
        year_range = (2022, 2026)
    
    # 批次筛选
    st.sidebar.markdown('<p class="filter-label">📦 批次选择</p>', unsafe_allow_html=True)
    all_batches = sorted(df['批次'].dropna().unique(), key=lambda x: extract_batch_number(x))
    selected_batches = st.sidebar.multiselect(
        "（支持批量取消勾选）",
        options=all_batches,
        default=all_batches
    )
    
    # 区域筛选
    st.sidebar.markdown('<p class="filter-label">🗺️ 省份/区域</p>', unsafe_allow_html=True)
    region_options = ['全部'] + list(get_province_region().keys())
    selected_region = st.sidebar.selectbox("选择区域", options=region_options)
    
    all_provinces = sorted(df['省份'].dropna().unique())
    if selected_region == '全部':
        selected_provinces = st.sidebar.multiselect("选择省份", options=all_provinces, default=all_provinces)
    else:
        region_provs = [p for p in all_provinces if p in get_province_region().get(selected_region, [])]
        selected_provinces = st.sidebar.multiselect(f"{selected_region}省份", options=region_provs, default=region_provs)
    
    # 企业角色
    st.sidebar.markdown('<p class="filter-label">🏢 企业角色</p>', unsafe_allow_html=True)
    all_roles = sorted(df['企业角色'].dropna().unique())
    selected_roles = st.sidebar.multiselect("选择企业角色", options=all_roles, default=all_roles)
    
    # 技术代际
    st.sidebar.markdown('<p class="filter-label">⚙️ 技术代际</p>', unsafe_allow_html=True)
    all_gens = sorted(df['技术代际'].dropna().unique())
    selected_generations = st.sidebar.multiselect("选择技术代际", options=all_gens, default=all_gens)
    
    return year_range, selected_batches, selected_region, selected_provinces, selected_roles, selected_generations

def apply_filters(df, year_range, selected_batches, selected_region, selected_provinces, selected_roles, selected_generations):
    """应用筛选条件"""
    filtered = df.copy()
    
    if year_range:
        filtered = filtered[(filtered['年份'] >= year_range[0]) & (filtered['年份'] <= year_range[1])]
    
    if selected_batches:
        filtered = filtered[filtered['批次'].isin(selected_batches)]
    
    if selected_region != '全部':
        region_provs = get_province_region().get(selected_region, [])
        filtered = filtered[filtered['省份'].isin(region_provs)]
    elif selected_provinces:
        filtered = filtered[filtered['省份'].isin(selected_provinces)]
    
    if selected_roles:
        filtered = filtered[filtered['企业角色'].isin(selected_roles)]
    
    if selected_generations:
        filtered = filtered[filtered['技术代际'].isin(selected_generations)]
    
    return filtered

# ============================================================
# 四、KPI指标卡
# ============================================================
def build_kpis(df, df_original):
    """构建顶部KPI指标卡"""
    total_records = len(df)
    total_batches = df['批次'].nunique()
    total_provinces = df['省份'].nunique()
    total_cities = df['城市'].nunique()
    
    years = df['年份'].dropna()
    time_span = f"{int(years.min())}-{int(years.max())}" if len(years) > 0 else "N/A"
    
    if len(df) > 0:
        top5_ratio = df['省份'].value_counts().head(5).sum() / len(df) * 100
    else:
        top5_ratio = 0
    
    kpis = [
        ("备案记录总数", f"{total_records:,}", "#00d4ff"),
        ("覆盖省份", f"{total_provinces}", "#4ecdc4"),
        ("覆盖城市", f"{total_cities}", "#ff6b6b"),
        ("批次数", f"{total_batches}", "#ffd93d"),
        ("时间跨度", time_span, "#6bcb77"),
        ("Top5集中度", f"{top5_ratio:.1f}%", "#9b59b6")
    ]
    
    cols = st.columns(6)
    for i, (label, value, color) in enumerate(kpis):
        with cols[i]:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-number" style="color:{color}">{value}</div>
                <div class="kpi-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================
# 五、图表构建函数
# ============================================================

def build_province_heatmap(df):
    """省份备案数量TOP10柱状图（替代中国地图）"""
    if '省份' not in df.columns or len(df) == 0:
        return go.Figure()
    
    top15 = df['省份'].value_counts().head(15)
    
    fig = go.Figure(go.Bar(
        x=top15.values,
        y=top15.index,
        orientation='h',
        marker_color=top15.values,
        marker_colorscale='Blues',
        text=top15.values,
        textposition='outside'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>各省份备案数量TOP15</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        showlegend=False,
        xaxis_title='备案数量',
        yaxis=dict(autorange='reversed')
    )
    fig.update_xaxes(gridcolor='#2a3f5f')
    
    return fig

def build_province_bar(df):
    """省份备案数量TOP10柱状图"""
    if '省份' not in df.columns or len(df) == 0:
        return go.Figure()
    
    top10 = df['省份'].value_counts().head(10)
    
    fig = go.Figure(go.Bar(
        x=top10.values,
        y=top10.index,
        orientation='h',
        marker_color=top10.values,
        marker_colorscale='Blues',
        text=top10.values,
        textposition='outside'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>省份TOP10</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        showlegend=False,
        xaxis_title='备案数量',
        yaxis=dict(autorange='reversed')
    )
    fig.update_xaxes(gridcolor='#2a3f5f')
    
    return fig

def build_city_top10(df):
    """城市TOP10柱状图"""
    if '城市' not in df.columns or len(df) == 0:
        return go.Figure()
    
    city_top10 = df['城市'].value_counts().head(10)
    
    fig = go.Figure(go.Bar(
        x=city_top10.values,
        y=city_top10.index,
        orientation='h',
        marker_color='#00d4ff',
        text=city_top10.values,
        textposition='outside'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>城市TOP10</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        showlegend=False,
        xaxis_title='备案数量',
        yaxis=dict(autorange='reversed')
    )
    fig.update_xaxes(gridcolor='#2a3f5f')
    
    return fig

def build_batch_trend(df):
    """批次备案趋势折线图"""
    if '批次' not in df.columns or len(df) == 0:
        return go.Figure()
    
    batch_counts = df.groupby('批次').size().reset_index(name='数量')
    batch_counts = batch_counts.sort_values('批次', key=lambda x: x.map(extract_batch_number))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=batch_counts['批次'],
        y=batch_counts['数量'],
        mode='lines+markers',
        line=dict(color='#00d4ff', width=2),
        marker=dict(size=8, color='#00d4ff'),
        fill='tozeroy',
        fillcolor='rgba(0,212,255,0.1)'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>批次备案趋势</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=0, r=10, t=40, b=30),
        showlegend=False
    )
    fig.update_xaxes(gridcolor='#2a3f5f', tickangle=0, tickfont=dict(size=9))
    fig.update_yaxes(gridcolor='#2a3f5f')
    
    return fig

def build_year_trend(df):
    """年度备案趋势图（修复文字重叠+补全年份+美化悬浮）"""
    if '备案年月' not in df.columns or len(df) == 0:
        return go.Figure()
    
    # 使用备案年月计算年份，而非发放日期
    df_copy = df.copy()
    df_copy['备案年份'] = pd.to_datetime(df_copy['备案日期']).dt.year
    year_counts = df_copy.groupby('备案年份').size().reset_index(name='数量')
    
    # 补齐2022-2026所有年份
    full_year_range = pd.DataFrame({'备案年份': [2022,2023,2024,2025,2026]})
    year_counts = pd.merge(full_year_range, year_counts, on='备案年份', how='left').fillna(0)
    year_counts['数量'] = year_counts['数量'].astype(int)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=year_counts['备案年份'],
        y=year_counts['数量'],
        marker_color='#4ecdc4',
        text=[f"{v:,}" if v > 0 else "无数据" for v in year_counts['数量']],
        textposition='outside',
        texttemplate='<span style="font-size:10px">%{text}</span>',
        hovertemplate='<b>%{x}年</b><br>备案总数：%{y:,}条<extra></extra>'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>年度备案趋势</b>', font=dict(color='#00d4ff', size=14)),
        height=240,
        margin=dict(l=10, r=10, t=45, b=30),
        showlegend=False,
        xaxis=dict(
            tickmode='linear',
            dtick=1,
            gridcolor='#2a3f5f',
            title='年份',
            title_font=dict(color="#ccd6f6")
        ),
        yaxis=dict(
            gridcolor='#2a3f5f',
            title='备案数量',
            title_font=dict(color="#ccd6f6")
        )
    )
    return fig

def build_monthly_trend(df):
    """月度备案趋势图"""
    if '备案年月' not in df.columns or len(df) == 0:
        return go.Figure()
    
    monthly = df.groupby('备案年月').size().reset_index(name='数量')
    monthly = monthly.sort_values('备案年月')
    monthly['年月_str'] = monthly['备案年月'].astype(str)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly['年月_str'],
        y=monthly['数量'],
        mode='lines+markers',
        line=dict(color='#ffd93d', width=2),
        marker=dict(size=6, color='#ffd93d')
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=9),
        title=dict(text='<b>月度备案趋势</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        showlegend=False
    )
    fig.update_xaxes(gridcolor='#2a3f5f', tickangle=-30, tickfont=dict(size=8))
    fig.update_yaxes(gridcolor='#2a3f5f')
    
    return fig

def build_role_pie(df):
    """企业角色饼图"""
    if '企业角色' not in df.columns or len(df) == 0:
        return go.Figure()
    
    role_counts = df['企业角色'].value_counts()
    
    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=role_counts.index,
        values=role_counts.values,
        hole=0.45,
        marker_colors=['#00d4ff', '#4ecdc4', '#ff6b6b', '#ffd93d']
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>企业角色分布</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(font=dict(color='white', size=9))
    )
    
    return fig

def build_gen_pie(df):
    """技术代际饼图"""
    if '技术代际' not in df.columns or len(df) == 0:
        return go.Figure()
    
    gen_counts = df['技术代际'].value_counts()
    
    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=gen_counts.index,
        values=gen_counts.values,
        hole=0.45,
        marker_colors=['#9b59b6', '#e74c3c', '#3498db', '#2ecc71']
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>技术代际分布</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True,
        legend=dict(font=dict(color='white', size=9))
    )
    
    return fig

def build_industry_sunburst(df):
    """行业分布旭日图：修复占比1000%+文字拥挤问题"""
    if '行业一级' not in df.columns or len(df) == 0:
        return go.Figure()
    
    try:
        # 1. 聚合二级行业数据
        industry_child = df.groupby(['行业一级', '行业二级']).size().reset_index(name='数量')
        total_all = industry_child['数量'].sum()
        
        # 计算二级细分行业全局占比
        industry_child['二级全局占比'] = round((industry_child['数量'] / total_all) * 100, 2)
        
        # 聚合一级行业，计算一级行业全局占比
        industry_parent = industry_child.groupby('行业一级')['数量'].sum().reset_index()
        industry_parent['一级全局占比'] = round((industry_parent['数量'] / total_all) * 100, 2)
        
        fig = px.sunburst(
            industry_child,
            path=["行业一级", "行业二级"],
            values='数量',
            title='<b>行业分布</b>',
            hover_data={
                "行业一级": True,
                "行业二级": True,
                "数量": True,
                "二级全局占比": True
            }
        )
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#0a0e17',
            font=dict(color='white', size=9),
            title_font=dict(color='#00d4ff', size=14),
            height=280,
            margin=dict(l=10, r=10, t=40, b=10)
        )
        
        # 关键：使用Plotly原生%{percentEntry} = 当前节点占全部数据的百分比，自动区分父子层级
        fig.update_traces(
            insidetextfont=dict(size=[7, 10], color='white'),
            insidetextorientation='auto',
            texttemplate='<b>%{label}</b><br>%{value}',
            # percentEntry：该节点占所有数据总和的百分比，官方原生变量，不会出现千分比错误
            hovertemplate='''
<b>行业名称：%{label}</b><br>
备案数量：%{value}<br>
全局占比：%{percentEntry:.2%}<extra></extra>
            '''
        )
        return fig
    except Exception as e:
        st.warning(f"行业图表加载异常: {e}")
        return go.Figure()

def build_region_ring(df):
    """四大区域环形图"""
    if '省份' not in df.columns:
        return go.Figure()
    
    region_map = get_province_region()
    region_stats = {}
    for region, provs in region_map.items():
        region_stats[region] = df[df['省份'].isin(provs)].shape[0]
    
    fig = go.Figure()
    fig.add_trace(go.Pie(
        labels=list(region_stats.keys()),
        values=list(region_stats.values()),
        hole=0.5,
        marker_colors=['#00d4ff', '#4ecdc4', '#ff6b6b', '#ffd93d'],
        textinfo='label+percent'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>四大区域分布</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=True
    )
    
    return fig

def build_concentration_bar(df):
    """前五省份集中度柱状图"""
    if '省份' not in df.columns:
        return go.Figure()
    
    top5 = df['省份'].value_counts().head(5)
    total = len(df)
    percentages = (top5 / total * 100).round(1)
    
    fig = go.Figure(go.Bar(
        x=percentages.values,
        y=top5.index,
        orientation='h',
        marker_color='#ff6b6b',
        text=[f'{v}%' for v in percentages.values],
        textposition='outside'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>前五省份集中度</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        showlegend=False,
        xaxis_title='占比(%)'
    )
    fig.update_xaxes(gridcolor='#2a3f5f')
    fig.update_yaxes(autorange='reversed')
    
    return fig

def build_forecast_chart(df):
    """趋势预测图"""
    if '备案年月' not in df.columns or len(df) == 0:
        return go.Figure()
    
    monthly = df.groupby('备案年月').size().reset_index(name='数量')
    monthly = monthly.sort_values('备案年月')
    
    fig = go.Figure()
    
    # 历史数据
    fig.add_trace(go.Scatter(
        x=monthly['备案年月'].astype(str),
        y=monthly['数量'],
        mode='lines+markers',
        line=dict(color='#00d4ff', width=2),
        name='历史数据'
    ))
    
    # 预测数据（线性拟合）
    if len(monthly) >= 3:
        values = monthly['数量'].values
        x_idx = np.arange(len(values))
        
        # 简单线性回归
        slope = (values[-1] - values[0]) / (len(values) - 1)
        intercept = values[-1] - slope * (len(values) - 1)
        
        # 未来6个月预测
        forecast_periods = 6
        forecast_x = np.arange(len(values), len(values) + forecast_periods)
        forecast = intercept + slope * forecast_x
        
        last_date = monthly['备案年月'].iloc[-1]
        forecast_dates = pd.period_range(start=last_date + 1, periods=forecast_periods, freq='M')
        
        fig.add_trace(go.Scatter(
            x=[str(d) for d in forecast_dates],
            y=forecast,
            mode='lines+markers',
            line=dict(color='#ff6b6b', width=2, dash='dash'),
            marker=dict(size=8, symbol='diamond'),
            name='预测值'
        ))
    
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='#0a0e17',
        paper_bgcolor='#0a0e17',
        font=dict(color='white', size=10),
        title=dict(text='<b>备案趋势与未来预测</b>', font=dict(color='#00d4ff', size=14)),
        height=260,
        margin=dict(l=10, r=10, t=40, b=30),
        legend=dict(font=dict(color='white'))
    )
    fig.update_xaxes(gridcolor='#2a3f5f', tickangle=-30)
    fig.update_yaxes(gridcolor='#2a3f5f')
    
    return fig

def build_scatter_map(df):
    """企业散点地图：仅聚焦中国区域，裁剪多余亚洲版图"""
    if '经度' not in df.columns or '纬度' not in df.columns or len(df) == 0:
        return go.Figure()
    
    # 筛选有坐标的数据
    scatter_data = df.dropna(subset=['经度', '纬度'])
    
    if len(scatter_data) == 0:
        return go.Figure()
    
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lat=scatter_data['纬度'],
        lon=scatter_data['经度'],
        mode='markers',
        marker=dict(
            size=5,
            color='#00d4ff',
            opacity=0.6,
            symbol='circle'
        ),
        text=scatter_data['企业名称'],
        hoverinfo='text'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#0a0e17',
        geo=dict(
            scope='asia',
            showframe=False,
            showcoastlines=True,
            coastlinecolor='#2a3f5f',
            bgcolor='#0a0e17',
            showland=True,
            landcolor='#1a1f35',
            countrycolor='#2a3f5f',
            lonaxis=dict(range=[72, 136]),
            lataxis=dict(range=[17, 55])
        ),
        height=380,
        margin=dict(l=5, r=5, t=10, b=10)
    )
    
    return fig

def build_recent_records(df):
    """最新备案企业列表"""
    if len(df) == 0:
        return []
    
    recent = df.sort_values('备案月份', ascending=False).head(10)
    records = []
    for _, row in recent.iterrows():
        record = f"<b>{row.get('企业名称', 'N/A')}</b><br>📍 {row.get('省份', 'N/A')}-{row.get('城市', 'N/A')}<br>🏢 {row.get('企业角色', 'N/A')}"
        records.append(record)
    
    return records

def build_insights(df):
    """短板诊断与对策建议"""
    if len(df) == 0:
        return
    
    # 计算各项指标
    top5_ratio = df['省份'].value_counts().head(5).sum() / len(df) * 100
    top1_ratio = df['省份'].value_counts().iloc[0] / len(df) * 100
    top1_province = df['省份'].value_counts().index[0] if len(df) > 0 else 'N/A'
    
    role_counts = df['企业角色'].value_counts()
    dominant_role = role_counts.index[0] if len(role_counts) > 0 else 'N/A'
    dominant_role_ratio = role_counts.iloc[0] / len(df) * 100 if len(role_counts) > 0 else 0
    
    city_counts = df['城市'].value_counts()
    top_city = city_counts.index[0] if len(city_counts) > 0 else 'N/A'
    top_city_ratio = city_counts.iloc[0] / len(df) * 100 if len(city_counts) > 0 else 0
    
    gen_counts = df['技术代际'].value_counts()
    top_gen = gen_counts.index[0] if len(gen_counts) > 0 else 'N/A'
    top_gen_ratio = gen_counts.iloc[0] / len(df) * 100 if len(gen_counts) > 0 else 0
    
    # 区域分析
    region_map = get_province_region()
    region_stats = {}
    for region, provs in region_map.items():
        region_stats[region] = df[df['省份'].isin(provs)].shape[0]
    max_region = max(region_stats, key=region_stats.get)
    min_region = min(region_stats, key=region_stats.get)
    
    st.markdown(f"""
    <div class="insight-box" style="margin-bottom:8px; padding:14px !important;">
        <div class="insight-title" style="color:#ff6b6b; margin-bottom:6px; padding-bottom:6px;">⚠️ 短板诊断</div>
        <ul class="insight-content" style="font-size:0.8em; line-height:1.5; margin:0; padding-left:16px;">
            <li style="margin-bottom:6px;"><strong>区域严重失衡：</strong>前五省份集中度达 {top5_ratio:.1f}%，{top1_province} 一省独占 {top1_ratio:.1f}%，头部效应极其显著</li>
            <li style="margin-bottom:6px;"><strong>城市高度集聚：</strong>{top_city} 占比 {top_city_ratio:.1f}%，资源分布极不均衡</li>
            <li style="margin-bottom:6px;"><strong>企业角色集中：</strong>{dominant_role} 占比 {dominant_role_ratio:.1f}%，产业链结构待优化</li>
            <li style="margin-bottom:6px;"><strong>技术代际偏态：</strong>{top_gen} 占比 {top_gen_ratio:.1f}%，大模型技术仍为主流</li>
            <li><strong>区域差异巨大：</strong>{max_region} 最强 vs {min_region} 最弱，区域发展严重不均衡</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="insight-box" style="padding:14px !important;">
        <div class="insight-title" style="color:#4ecdc4; margin-bottom:6px; padding-bottom:6px;">💡 对策建议</div>
        <ul class="insight-content" style="font-size:0.8em; line-height:1.5; margin:0; padding-left:16px;">
            <li style="margin-bottom:6px;"><strong>区域协同发展战略：</strong>建设中西部AI算法产业园区，引导头部企业在中西部设立分支机构</li>
            <li style="margin-bottom:6px;"><strong>精准扶持政策：</strong>设立AI算法发展专项基金，对东北、中西部地区企业提供税收优惠和补贴</li>
            <li style="margin-bottom:6px;"><strong>均衡发展机制：</strong>建立跨区域算力协同网络，降低中西部企业AI使用成本</li>
            <li style="margin-bottom:6px;"><strong>生态体系建设：</strong>培育细分领域冠军企业，丰富算法应用场景，扩大产业覆盖面</li>
            <li><strong>人才培养布局：</strong>加强中西部高校AI学科建设，建立多点支撑的人才培养体系</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 六、右侧动态列表
# ============================================================
def build_right_panel(df):
    """构建右侧最新备案企业，固定高度滚动容器，自动滚动"""
    from streamlit.components.v1 import html as st_html
    
    st.markdown('<p class="section-title">📋 最新备案企业</p>', unsafe_allow_html=True)
    
    recent = df.sort_values('备案月份', ascending=False).head(20)
    
    # 内联样式，确保iframe内样式生效
    scroll_html = f'''
    <style>
    .scroll-record-box {{
        height: 460px !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        padding-right: 6px;
        box-sizing: border-box;
        background: #0a0e17;
    }}
    .scroll-record-box::-webkit-scrollbar {{ width: 4px; }}
    .scroll-record-box::-webkit-scrollbar-track {{ background: #0a0e17; }}
    .scroll-record-box::-webkit-scrollbar-thumb {{ background: #2a3f5f; border-radius: 2px; }}
    .scroll-record-box::-webkit-scrollbar-thumb:hover {{ background: #00d4ff; }}
    .data-list {{
        margin-bottom: 4px !important;
        padding: 6px 10px !important;
        background: linear-gradient(145deg, rgba(26,31,53,0.95), rgba(13,21,38,0.95));
        border: 1px solid #2a3f5f;
        border-radius: 6px;
    }}
    .data-list-item {{
        line-height: 1.4;
        font-size: 0.8em;
        color: #ccd6f6;
    }}
    </style>
    <div class="scroll-record-box" id="autoScrollBox">
    '''
    
    for _, row in recent.iterrows():
        company = row.get('企业名称', 'N/A')
        province = row.get('省份', 'N/A')
        city = row.get('城市', 'N/A')
        role = row.get('企业角色', 'N/A')
        batch = row.get('批次', 'N/A')
        item_html = f'<div class="data-list"><div class="data-list-item"><b style="color:#00d4ff;">{company[:14]}{"..." if len(str(company))>14 else ""}</b><br>📍 {province}-{city} | {role}<br>📦 {batch}</div></div>'
        scroll_html += item_html
    
    scroll_html += '</div>'
    scroll_html += '''
    <script>
    (function() {
        var box = document.getElementById('autoScrollBox');
        if (box) {
            function autoScroll() {
                if (box.scrollTop >= box.scrollHeight - box.clientHeight) {
                    box.scrollTop = 0;
                } else {
                    box.scrollTop += 1;
                }
            }
            setInterval(autoScroll, 50);
        }
    })();
    </script>
    '''
    st_html(scroll_html, height=500, scrolling=False)

# ============================================================
# 封面页
# ============================================================
def build_cover_page():
    """构建封面页"""
    st.markdown("""
    <style>
        .cover-container {
            background: linear-gradient(135deg, #0a0e17 0%, #1a1f35 50%, #0d1526 100%);
            padding: 8px 30px !important;
            display: flex;
            flex-direction: column;
            gap: 12px !important;
        }
        .cover-title {
            font-size: 2.2em;
            font-weight: bold;
            color: #00d4ff;
            text-align: center;
            text-shadow: 0 0 20px rgba(0,212,255,0.4);
            margin: 0 0 6px 0 !important;
        }
        .cover-subtitle {
            font-size: 1.1em;
            color: #8892b0;
            text-align: center;
            margin: 0 0 15px 0 !important;
        }
        /* 核心修改：取消固定最小高度，自适应内容高度 */
        .cover-card {
            background: linear-gradient(145deg, rgba(26,31,53,0.95), rgba(13,21,38,0.95));
            border: 1px solid #2a3f5f;
            border-radius: 12px;
            /* 取消固定min-height，高度跟随内容自适应 */
            padding: 12px 16px !important;
            margin-bottom: 0px !important;
            display: flex;
            flex-direction: column;
        }
        .cover-card-title {
            color: #00d4ff;
            font-size: 1.1em;
            font-weight: bold;
            margin-bottom: 8px !important;
            padding-bottom: 6px !important;
            border-bottom: 2px solid #00d4ff;
        }
        .cover-card-content {
            color: #ccd6f6;
            font-size: 0.88em;
            line-height: 1.5 !important;
            /* 表格紧贴标题，消除底部空白 */
            flex-grow: 0;
        }
        /* 表格垂直紧凑，无多余留白 */
        .cover-card-content table {
            width: 100%;
            border-collapse: collapse;
            margin: 0 !important;
        }
        .cover-card-content td {
            padding: 5px 10px !important;
            border: 1px solid #2a3f5f;
        }
        .cover-card-content td:first-child {
            color: #00d4ff;
            font-weight: bold;
            width: 30%;
        }
        .cover-card-content table.tall-rows td {
            padding: 8px 10px !important;
        }
        .cover-objective {
            background: rgba(0,212,255,0.05);
            border-left: 4px solid #00d4ff;
            padding: 6px 12px !important;
            margin-bottom: 4px !important;
            color: #ccd6f6;
            font-size: 0.86em;
            line-height: 1.35 !important;
        }
        .cover-nav {
            background: rgba(0,212,255,0.1);
            border: 1px solid #00d4ff;
            border-radius: 8px;
            padding: 12px !important;
            text-align: center;
            color: #ccd6f6;
            margin-top: 10px !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="cover-container">', unsafe_allow_html=True)
    
    # 主标题
    st.markdown('<p class="cover-title">🤖 中国人工智能算法提供商数据大屏</p>', unsafe_allow_html=True)
    st.markdown('<p class="cover-subtitle">基于2022.8—2026.5国家网信办17批备案数据的分布特征、发展态势与趋势预测</p>', unsafe_allow_html=True)
    
    # 三列卡片
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="cover-card">
            <div class="cover-card-title">📚 课程信息</div>
            <div class="cover-card-content">
                <table class="tall-rows">
                    <tr><td>课程名称</td><td>数据可视化（2026春）</td></tr>
                    <tr><td>作业类型</td><td>期末课程作业</td></tr>
                    <tr><td>所属学院</td><td>北京邮电大学经济管理学院</td></tr>
                    <tr><td>指导老师</td><td>吴俊</td></tr>
                </table>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="cover-card">
            <div class="cover-card-title">👥 小组信息</div>
            <div class="cover-card-content">
                <table>
                    <tr><td style="width:36%"><b>姓名</b></td><td><b>身份</b></td><td><b>学号</b></td><td><b>分工</b></td></tr>
                    <tr><td>赵可欣</td><td>组长</td><td>--</td><td>统筹规划</td></tr>
                    <tr><td>覃飞扬</td><td>组员</td><td>1111111111</td><td>数据处理</td></tr>
                    <tr><td>黄思颖</td><td>组员</td><td>--</td><td>可视化开发</td></tr>
                    <tr><td>袁文千</td><td>组员</td><td>--</td><td>报告撰写</td></tr>
                </table>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="cover-card">
            <div class="cover-card-title">📊 数据说明</div>
            <div class="cover-card-content">
                <table>
                    <tr><td>数据来源</td><td>国家网信办AI算法备案</td></tr>
                    <tr><td>时间范围</td><td>2022.8 — 2026.5</td></tr>
                    <tr><td>批次数</td><td>17批（实际18批）</td></tr>
                    <tr><td>记录数</td><td>8008条</td></tr>
                    <tr><td>字段数</td><td>22个</td></tr>
                </table>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 研究目标
    st.markdown("""
    <div class="cover-card">
        <div class="cover-card-title">🎯 研究目标</div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px;">
            <div>
                <div class="cover-objective">📍 <strong>地理分布特征：</strong>分析AI算法备案企业的空间分布格局，识别聚集区与稀疏区</div>
                <div class="cover-objective">📈 <strong>发展态势分析：</strong>追踪2022-2026年备案数量变化趋势，评估产业发展速度</div>
                <div class="cover-objective">✨ <strong>未来趋势预测：</strong>基于历史数据预测未来3-5年AI算法产业的发展方向</div>
            </div>
            <div>
                <div class="cover-objective">⚠️ <strong>短板诊断：</strong>识别区域发展不均衡、头部集聚等问题</div>
                <div class="cover-objective">💡 <strong>对策建议：</strong>提出区域协同、产业扶持、生态建设等建议</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # 导航提示
    st.markdown("""
    <div class="cover-nav">
        👆 点击上方「<strong>数据大屏</strong>」标签页进入正文分析
    </div>
    """, unsafe_allow_html=True)
    
# ============================================================
# 七、大屏页面
# ============================================================
def build_dashboard_page():
    """构建大屏页面"""
    # 加载数据
    df_original = load_data()
    
    if df_original.empty:
        st.error("数据加载失败，请检查数据文件路径！")
        return
    
    # 左侧筛选栏
    with st.sidebar:
        year_range, selected_batches, selected_region, selected_provinces, selected_roles, selected_generations = build_sidebar_filters(df_original)
    
    # 应用筛选
    df_filtered = apply_filters(df_original, year_range, selected_batches, selected_region, selected_provinces, selected_roles, selected_generations)
    
    # 顶部标题
    st.markdown('<p class="header-title">🤖 中国人工智能算法提供商时空演化与产业结构监测大屏</p>', unsafe_allow_html=True)
    st.markdown('<p class="header-subtitle">基于2022.8—2026.5国家网信办17批备案数据的分布特征、发展态势与趋势预测</p>', unsafe_allow_html=True)
    
    # ========== 第一行：KPI指标 ==========
    st.markdown('<p class="section-title">📊 核心指标总览</p>', unsafe_allow_html=True)
    build_kpis(df_filtered, df_original)
    
    # ========== 第二行：主可视化区 ==========
    main_area, right_area = st.columns([4, 1], gap="small")
    
    with right_area:
        build_right_panel(df_filtered)
    
    with main_area:
        # 第一行：城市 + 两个省份图
        row1_col1, row1_col2, row1_col3 = st.columns([1, 2, 2], gap="small")
        
        with row1_col1:
            st.plotly_chart(build_city_top10(df_filtered), use_container_width=True)
        
        with row1_col2:
            st.plotly_chart(build_province_heatmap(df_filtered), use_container_width=True)
        
        with row1_col3:
            st.plotly_chart(build_province_bar(df_filtered), use_container_width=True)
        
        # 第二行：批次趋势 + 年度趋势
        row2_col1, row2_col2 = st.columns([2.2, 1], gap="small")
        
        with row2_col1:
            st.plotly_chart(build_batch_trend(df_filtered), use_container_width=True)
        
        with row2_col2:
            st.plotly_chart(build_year_trend(df_filtered), use_container_width=True)
    
    # ========== 第三行：结构分析 ==========
    st.markdown('<p class="section-title">🏢 企业结构与行业分布</p>', unsafe_allow_html=True)
    
    struct_col1, struct_col2, struct_col3 = st.columns(3)
    with struct_col1:
        st.plotly_chart(build_role_pie(df_filtered), use_container_width=True)
    with struct_col2:
        st.plotly_chart(build_gen_pie(df_filtered), use_container_width=True)
    with struct_col3:
        st.plotly_chart(build_industry_sunburst(df_filtered), use_container_width=True)
    
    # ========== 第四行：集中度与预测 ==========
    st.markdown('<p class="section-title">📈 集中度分析与趋势预测</p>', unsafe_allow_html=True)
    
    analysis_col1, analysis_col2, analysis_col3 = st.columns(3)
    with analysis_col1:
        st.plotly_chart(build_region_ring(df_filtered), use_container_width=True)
    with analysis_col2:
        st.plotly_chart(build_concentration_bar(df_filtered), use_container_width=True)
    with analysis_col3:
        st.plotly_chart(build_forecast_chart(df_filtered), use_container_width=True)
    
    # ========== 第五行：地图 + 诊断建议 左右并排布局 ==========
    st.markdown('<p class="section-title">🗺️ 企业地理分布与产业诊断分析</p>', unsafe_allow_html=True)
    map_col, insight_col = st.columns([1, 1])

    with map_col:
        st.plotly_chart(build_scatter_map(df_filtered), use_container_width=True)

    with insight_col:
        build_insights(df_filtered)
    
    # 页脚
    st.markdown(f"""
    <div style="text-align:center; color:#8892b0; padding:10px 0;">
        <p>数据来源：国家互联网信息办公室人工智能算法备案信息 | 更新时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 八、主程序入口
# ============================================================
def main():
    """主程序"""
    # 使用标签页切换封面和大屏
    page = st.tabs(["🏠 封面页", "📊 数据大屏"])
    
    with page[0]:
        build_cover_page()
    
    with page[1]:
        build_dashboard_page()

if __name__ == "__main__":
    main()
