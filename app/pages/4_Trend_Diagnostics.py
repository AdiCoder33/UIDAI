"""
Page 4: Trend Diagnostics
OHRS vs ATGI analysis and anomaly score distributions
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.utils.data_loader import load_all_data, merge_anomaly_features, filter_unknown_codes
from app.utils.constants import RISK_COLORS, LOW_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD


st.set_page_config(page_title="Trend Diagnostics - UIDAI Dashboard", page_icon="📈", layout="wide")

st.title("📈 Trend Diagnostics")
st.markdown("**Deep-dive analysis of OTP Health Risk (OHRS) and Age-Transition Gap Index (ATGI)**")
st.markdown("---")


# Load merged data
merged_df = merge_anomaly_features()
merged_clean = filter_unknown_codes(merged_df)


# OHRS vs ATGI Trend Comparison
st.subheader("🔍 OHRS vs ATGI Monthly Trends")

st.info("""
**OHRS (OTP Health Risk Score):** Measures OTP reachability decay based on mobile update patterns  
**ATGI (Age-Transition Gap Index):** Quantifies delays in biometric updates for age-transitioning youth (5-17 years)
""")

# Calculate monthly averages
monthly_trends = merged_clean.groupby('month').agg({
    'OHRS': 'mean',
    'ATGI': 'mean',
    'final_anomaly_score': 'mean'
}).reset_index()

# Dual-axis line chart
fig_dual = go.Figure()

# OHRS line
fig_dual.add_trace(go.Scatter(
    x=monthly_trends['month'],
    y=monthly_trends['OHRS'],
    name='OHRS (OTP Health Risk)',
    mode='lines+markers',
    line=dict(color='#3498db', width=3),
    yaxis='y'
))

# ATGI line
fig_dual.add_trace(go.Scatter(
    x=monthly_trends['month'],
    y=monthly_trends['ATGI'],
    name='ATGI (Age-Transition Gap)',
    mode='lines+markers',
    line=dict(color='#e74c3c', width=3),
    yaxis='y2'
))

# Final anomaly score line
fig_dual.add_trace(go.Scatter(
    x=monthly_trends['month'],
    y=monthly_trends['final_anomaly_score'],
    name='Final Anomaly Score',
    mode='lines+markers',
    line=dict(color='#f39c12', width=2, dash='dot'),
    yaxis='y'
))

fig_dual.update_layout(
    title="Comparative Trend Analysis: OHRS, ATGI, and Anomaly Scores",
    xaxis=dict(title="Month"),
    yaxis=dict(
        title="OHRS / Anomaly Score",
        titlefont=dict(color="#3498db"),
        tickfont=dict(color="#3498db")
    ),
    yaxis2=dict(
        title="ATGI",
        titlefont=dict(color="#e74c3c"),
        tickfont=dict(color="#e74c3c"),
        anchor="x",
        overlaying="y",
        side="right"
    ),
    hovermode='x unified',
    height=500,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    )
)

st.plotly_chart(fig_dual, use_container_width=True)


# Key Insights
col1, col2, col3 = st.columns(3)

with col1:
    avg_ohrs = merged_clean['OHRS'].mean()
    st.metric(
        "Average OHRS",
        f"{avg_ohrs:.3f}",
        delta="Lower is better",
        delta_color="inverse"
    )

with col2:
    avg_atgi = merged_clean['ATGI'].mean()
    st.metric(
        "Average ATGI",
        f"{avg_atgi:.3f}",
        delta="Lower is better",
        delta_color="inverse"
    )

with col3:
    correlation = merged_clean[['OHRS', 'ATGI']].corr().iloc[0, 1]
    st.metric(
        "OHRS-ATGI Correlation",
        f"{correlation:.3f}",
        help="Correlation coefficient between OHRS and ATGI"
    )


# Anomaly Score Distribution
st.markdown("---")
st.subheader("📊 Anomaly Score Distribution")

# Categorize scores into risk bins
def categorize_score(score):
    if pd.isna(score):
        return 'Unknown'
    elif score < LOW_RISK_THRESHOLD:
        return 'Low Risk'
    elif score < MEDIUM_RISK_THRESHOLD:
        return 'Medium Risk'
    else:
        return 'High Risk'

merged_clean['score_category'] = merged_clean['final_anomaly_score'].apply(categorize_score)

score_distribution = merged_clean['score_category'].value_counts().reset_index()
score_distribution.columns = ['Risk Level', 'Count']

# Histogram
fig_hist = px.histogram(
    merged_clean,
    x='final_anomaly_score',
    nbins=50,
    color='score_category',
    color_discrete_map=RISK_COLORS,
    title="Distribution of Final Anomaly Scores",
    labels={'final_anomaly_score': 'Anomaly Score', 'count': 'Frequency'},
    category_orders={'score_category': ['Low Risk', 'Medium Risk', 'High Risk']}
)

fig_hist.add_vline(
    x=LOW_RISK_THRESHOLD,
    line_dash="dash",
    line_color="orange",
    annotation_text="Low → Medium",
    annotation_position="top"
)

fig_hist.add_vline(
    x=MEDIUM_RISK_THRESHOLD,
    line_dash="dash",
    line_color="red",
    annotation_text="Medium → High",
    annotation_position="top"
)

fig_hist.update_layout(height=400)
st.plotly_chart(fig_hist, use_container_width=True)


# Persistent vs New Risk Comparison
st.markdown("---")
st.subheader("🔄 Persistent vs Newly High-Risk Zones")

col1, col2 = st.columns(2)

with col1:
    # Persistent risk zones
    persistent_count = merged_clean[merged_clean['persistent_risk_zone'] == True].shape[0]
    new_high_risk = merged_clean[
        (merged_clean['high_risk_flag'] == True) & 
        (merged_clean['persistent_risk_zone'] == False)
    ].shape[0]
    
    comparison_data = pd.DataFrame({
        'Category': ['Persistent Risk\n(≥3 months)', 'Newly High-Risk\n(Current month)'],
        'Count': [persistent_count, new_high_risk]
    })
    
    fig_donut = px.pie(
        comparison_data,
        values='Count',
        names='Category',
        title="Risk Zone Classification",
        color='Category',
        color_discrete_map={
            'Persistent Risk\n(≥3 months)': RISK_COLORS['Persistent Risk'],
            'Newly High-Risk\n(Current month)': RISK_COLORS['High Risk']
        },
        hole=0.4
    )
    
    fig_donut.update_traces(textposition='inside', textinfo='percent+label+value')
    fig_donut.update_layout(height=400)
    
    st.plotly_chart(fig_donut, use_container_width=True)

with col2:
    # Feature contribution analysis
    st.markdown("**Feature Contribution to High-Risk Scores**")
    
    high_risk_data = merged_clean[merged_clean['final_anomaly_score'] >= MEDIUM_RISK_THRESHOLD]
    
    if len(high_risk_data) > 0:
        feature_avgs = high_risk_data[[
            'OHRS', 'ATGI', 
            'mobile_update_volatility_3m',
            'mobile_update_spike_ratio',
            'age_transition_gap'
        ]].mean().reset_index()
        
        feature_avgs.columns = ['Feature', 'Average Value']
        
        fig_features = px.bar(
            feature_avgs,
            x='Average Value',
            y='Feature',
            orientation='h',
            color='Average Value',
            color_continuous_scale='Reds',
            title="Average Feature Values for High-Risk Zones"
        )
        
        fig_features.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_features, use_container_width=True)
    else:
        st.info("No high-risk zones in current dataset.")


# OHRS vs ATGI Scatter Plot
st.markdown("---")
st.subheader("🎯 OHRS vs ATGI Scatter Analysis")

fig_scatter = px.scatter(
    merged_clean.sample(min(5000, len(merged_clean))),  # Sample for performance
    x='OHRS',
    y='ATGI',
    color='final_anomaly_score',
    color_continuous_scale='Reds',
    size='final_anomaly_score',
    hover_data=['state', 'district', 'month'],
    title="OHRS vs ATGI Relationship (Sample of records)",
    labels={
        'OHRS': 'OTP Health Risk Score',
        'ATGI': 'Age-Transition Gap Index',
        'final_anomaly_score': 'Anomaly Score'
    },
    opacity=0.6
)

fig_scatter.update_layout(height=500)
st.plotly_chart(fig_scatter, use_container_width=True)


# Feature Statistics Table
st.markdown("---")
st.subheader("📋 Feature Statistics Summary")

feature_stats = merged_clean[[
    'OHRS', 'ATGI', 'final_anomaly_score',
    'mobile_update_volatility_3m', 'mobile_update_spike_ratio',
    'age_transition_gap', 'adult_share'
]].describe().T

feature_stats = feature_stats.round(3)
feature_stats.columns = ['Count', 'Mean', 'Std Dev', 'Min', '25%', '50%', '75%', 'Max']

st.dataframe(
    feature_stats,
    use_container_width=True,
    height=300
)


# Correlation Heatmap
with st.expander("🔗 Feature Correlation Matrix"):
    correlation_features = [
        'OHRS', 'ATGI', 'final_anomaly_score',
        'mobile_update_volatility_3m', 'mobile_update_spike_ratio',
        'biometric_update_rate_adult', 'adult_share'
    ]
    
    # Check which features exist
    available_features = [f for f in correlation_features if f in merged_clean.columns]
    
    if len(available_features) >= 2:
        corr_matrix = merged_clean[available_features].corr().round(2)
        
        fig_heatmap = px.imshow(
            corr_matrix,
            text_auto=True,
            color_continuous_scale='RdBu_r',
            aspect="auto",
            title="Feature Correlation Heatmap"
        )
        
        fig_heatmap.update_layout(height=500)
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.warning("Insufficient features for correlation analysis.")


# Export diagnostics data
st.markdown("---")

if st.button("📥 Download Diagnostic Dataset", use_container_width=True):
    diagnostic_export = merged_clean[[
        'month', 'state', 'district', 'pincode',
        'OHRS', 'ATGI', 'final_anomaly_score',
        'high_risk_flag', 'persistent_risk_zone'
    ]].copy()
    
    csv_data = diagnostic_export.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=f"uidai_diagnostics_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )
