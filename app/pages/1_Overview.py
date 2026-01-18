"""
Page 1: Overview Dashboard
KPI Summary and System-Wide Trends
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.utils.data_loader import load_all_data, filter_unknown_codes, get_latest_month
from app.utils.constants import RISK_COLORS, LOW_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD


st.set_page_config(page_title="Overview - UIDAI Dashboard", page_icon="📊", layout="wide")

st.title("📊 Overview Dashboard")
st.markdown("**System-wide KPIs and risk trends across India**")
st.markdown("---")


# Load data
anomaly_df, features_df, watchlist_df = load_all_data()

# Filter unknown codes
anomaly_clean = filter_unknown_codes(anomaly_df)
watchlist_clean = filter_unknown_codes(watchlist_df)

# Get latest month
latest_month = get_latest_month(anomaly_clean)

# Calculate KPIs
total_pincodes = anomaly_clean['pincode'].nunique()
high_risk_pincodes = anomaly_clean[
    (anomaly_clean['high_risk_flag'] == True) | 
    (anomaly_clean['persistent_risk_zone'] == True)
]['pincode'].nunique()

persistent_zones = anomaly_clean[
    anomaly_clean['persistent_risk_zone'] == True
]['pincode'].nunique()

# Calculate MoM change
latest_month_data = anomaly_clean[anomaly_clean['month'] == latest_month]
months_sorted = sorted(anomaly_clean['month'].unique())

if len(months_sorted) >= 2:
    previous_month = months_sorted[-2]
    prev_month_data = anomaly_clean[anomaly_clean['month'] == previous_month]
    
    prev_high_risk = prev_month_data[
        (prev_month_data['high_risk_flag'] == True) | 
        (prev_month_data['persistent_risk_zone'] == True)
    ]['pincode'].nunique()
    
    if prev_high_risk > 0:
        mom_change = ((high_risk_pincodes - prev_high_risk) / prev_high_risk) * 100
    else:
        mom_change = 0
else:
    mom_change = 0

# Average anomaly score for latest month
avg_score = latest_month_data['final_anomaly_score'].mean()


# Display KPI Cards
st.subheader("🎯 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Pincodes Monitored",
        value=f"{total_pincodes:,}",
        delta=f"{anomaly_clean['state'].nunique()} states"
    )

with col2:
    st.metric(
        label="High-Risk Pincodes",
        value=f"{high_risk_pincodes:,}",
        delta=f"{(high_risk_pincodes/total_pincodes*100):.1f}% of total",
        delta_color="inverse"
    )

with col3:
    st.metric(
        label="Persistent Risk Zones",
        value=f"{persistent_zones:,}",
        delta="≥3 consecutive months",
        delta_color="off"
    )

with col4:
    st.metric(
        label="MoM Risk Change",
        value=f"{mom_change:+.1f}%",
        delta="vs previous month",
        delta_color="inverse"
    )

st.markdown("---")


# Monthly Risk Trend Chart
st.subheader("📈 Monthly Risk Trends")

# Categorize risks
def categorize_row(row):
    if row['persistent_risk_zone']:
        return 'Persistent Risk'
    elif row['final_anomaly_score'] >= MEDIUM_RISK_THRESHOLD:
        return 'High Risk'
    elif row['final_anomaly_score'] >= LOW_RISK_THRESHOLD:
        return 'Medium Risk'
    else:
        return 'Low Risk'

anomaly_clean['risk_category'] = anomaly_clean.apply(categorize_row, axis=1)

# Group by month and risk category
monthly_trends = anomaly_clean.groupby(['month', 'risk_category']).size().reset_index(name='count')

# Create stacked area chart
fig = px.area(
    monthly_trends,
    x='month',
    y='count',
    color='risk_category',
    color_discrete_map=RISK_COLORS,
    title="Risk Category Distribution Over Time",
    labels={'count': 'Number of Records', 'month': 'Month', 'risk_category': 'Risk Level'},
    category_orders={'risk_category': ['Low Risk', 'Medium Risk', 'High Risk', 'Persistent Risk']}
)

fig.update_layout(
    hovermode='x unified',
    height=400,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)

st.plotly_chart(fig, use_container_width=True)


# Top States and Summary
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🗺️ Top 5 High-Risk States")
    
    high_risk_states = anomaly_clean[
        (anomaly_clean['high_risk_flag'] == True) | 
        (anomaly_clean['persistent_risk_zone'] == True)
    ].groupby('state')['pincode'].nunique().nlargest(5).reset_index()
    
    high_risk_states.columns = ['State', 'High-Risk Pincodes']
    high_risk_states['State'] = high_risk_states['State'].str.title()
    
    # Bar chart
    fig_states = px.bar(
        high_risk_states,
        x='High-Risk Pincodes',
        y='State',
        orientation='h',
        color='High-Risk Pincodes',
        color_continuous_scale='Reds',
        text='High-Risk Pincodes'
    )
    
    fig_states.update_traces(texttemplate='%{text}', textposition='outside')
    fig_states.update_layout(
        showlegend=False,
        height=300,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    st.plotly_chart(fig_states, use_container_width=True)

with col2:
    st.subheader("⚠️ Primary Risk Factors")
    
    # Parse reason codes
    all_reasons = []
    for reasons in watchlist_clean['reason_codes'].dropna():
        if reasons and str(reasons) != 'nan':
            all_reasons.extend([r.strip() for r in str(reasons).split(';')])
    
    if all_reasons:
        from collections import Counter
        reason_counts = Counter(all_reasons)
        top_reasons = pd.DataFrame(
            reason_counts.most_common(5),
            columns=['Reason', 'Count']
        )
        
        # Pie chart
        fig_reasons = px.pie(
            top_reasons,
            values='Count',
            names='Reason',
            title="Top 5 Anomaly Reasons",
            color_discrete_sequence=px.colors.sequential.Oranges_r
        )
        
        fig_reasons.update_traces(textposition='inside', textinfo='percent+label')
        fig_reasons.update_layout(height=300, showlegend=False)
        
        st.plotly_chart(fig_reasons, use_container_width=True)
    else:
        st.info("No reason codes available in current dataset.")


# Auto-generated Summary
st.markdown("---")
st.subheader("📝 Executive Summary")

summary_text = f"""
**Monitoring Period:** {anomaly_clean['month'].min()} to {latest_month}

**Current System Status:**
- Monitoring **{total_pincodes:,} pincodes** across **{anomaly_clean['state'].nunique()} states** and **{anomaly_clean['district'].nunique()} districts**
- **{high_risk_pincodes:,} pincodes** ({high_risk_pincodes/total_pincodes*100:.1f}%) flagged as high-risk
- **{persistent_zones:,} persistent risk zones** require immediate intervention (≥3 consecutive months of high risk)

**Trend Analysis:**
- High-risk pincodes {'increased' if mom_change > 0 else 'decreased'} by **{abs(mom_change):.1f}%** compared to previous month
- Average anomaly score for {latest_month}: **{avg_score:.3f}**
{'- ⚠️ **ALERT:** Significant upward trend requires immediate attention' if mom_change > 10 else ''}

**Priority Geographic Zones:**
"""

for idx, row in high_risk_states.iterrows():
    summary_text += f"\n{idx + 1}. **{row['State']}**: {row['High-Risk Pincodes']} high-risk pincodes"

summary_text += f"""

**Recommended Actions:**
- Review the **Watchlist** page for detailed intervention priorities
- Check **Geographic View** for spatial distribution of risks
- Analyze **Trend Diagnostics** to understand root causes
- Use **Action Planning** to organize field interventions
"""

st.markdown(summary_text)


# Data Quality Indicators
with st.expander("ℹ️ Data Quality Metrics"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", f"{len(anomaly_clean):,}")
        st.metric("Months Covered", anomaly_clean['month'].nunique())
    
    with col2:
        missing_reasons = watchlist_clean['reason_codes'].isna().sum()
        st.metric("Watchlist Entries", f"{len(watchlist_clean):,}")
        st.metric("Entries with Reasons", f"{len(watchlist_clean) - missing_reasons:,}")
    
    with col3:
        st.metric("States Monitored", anomaly_clean['state'].nunique())
        st.metric("Districts Monitored", anomaly_clean['district'].nunique())
