"""
Page 2: Geographic Risk View
Interactive state and district-level risk visualization
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.utils.data_loader import load_all_data, filter_unknown_codes
from app.utils.constants import RISK_COLORS, LOW_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD


st.set_page_config(page_title="Geographic View - UIDAI Dashboard", page_icon="🗺️", layout="wide")

st.title("🗺️ Geographic Risk View")
st.markdown("**State and district-level risk distribution across India**")
st.markdown("---")


# Load data
anomaly_df, features_df, watchlist_df = load_all_data()

# Filter unknown codes
anomaly_clean = filter_unknown_codes(anomaly_df)
watchlist_clean = filter_unknown_codes(watchlist_df)


# Sidebar Filters
st.sidebar.header("🔍 Filters")

# Month filter
months_available = sorted(anomaly_clean['month'].unique(), reverse=True)
selected_months = st.sidebar.multiselect(
    "Select Month(s)",
    options=months_available,
    default=[months_available[0]] if months_available else []
)

# Risk category filter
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

risk_categories = ['Low Risk', 'Medium Risk', 'High Risk', 'Persistent Risk']
selected_risks = st.sidebar.multiselect(
    "Risk Category",
    options=risk_categories,
    default=['High Risk', 'Persistent Risk']
)

# State filter
states_available = sorted([s.title() for s in anomaly_clean['state'].unique() if s != '100000'])
selected_states = st.sidebar.multiselect(
    "Select State(s) (optional)",
    options=states_available,
    default=[]
)

# Apply filters
filtered_df = anomaly_clean.copy()

if selected_months:
    filtered_df = filtered_df[filtered_df['month'].isin(selected_months)]

if selected_risks:
    filtered_df = filtered_df[filtered_df['risk_category'].isin(selected_risks)]

if selected_states:
    selected_states_lower = [s.lower() for s in selected_states]
    filtered_df = filtered_df[filtered_df['state'].isin(selected_states_lower)]


# State-level Heatmap
st.subheader("🗺️ State-Level Risk Heatmap")

state_risk_summary = filtered_df.groupby('state').agg({
    'pincode': 'nunique',
    'final_anomaly_score': 'mean'
}).reset_index()

state_risk_summary.columns = ['state', 'high_risk_pincodes', 'avg_anomaly_score']
state_risk_summary['state_title'] = state_risk_summary['state'].str.title()

# Create choropleth-style bar chart (since we don't have geographic boundaries)
fig_map = px.bar(
    state_risk_summary.nlargest(20, 'high_risk_pincodes'),
    x='high_risk_pincodes',
    y='state_title',
    orientation='h',
    color='avg_anomaly_score',
    color_continuous_scale='Reds',
    title=f"Top 20 States by High-Risk Pincode Density ({', '.join(selected_risks)})",
    labels={
        'high_risk_pincodes': 'Number of High-Risk Pincodes',
        'state_title': 'State',
        'avg_anomaly_score': 'Avg Anomaly Score'
    },
    hover_data={'avg_anomaly_score': ':.3f'}
)

fig_map.update_layout(
    height=600,
    yaxis={'categoryorder': 'total ascending'},
    showlegend=True
)

st.plotly_chart(fig_map, use_container_width=True)


# District-Level Analysis
st.markdown("---")
st.subheader("🏘️ District-Level Drill-Down")

# Select state for district drill-down
col1, col2 = st.columns([1, 3])

with col1:
    available_states_for_district = sorted(filtered_df['state'].unique())
    available_states_titled = [s.title() for s in available_states_for_district]
    
    if available_states_titled:
        selected_state_for_district = st.selectbox(
            "Select State for District View",
            options=available_states_titled,
            index=0
        )
    else:
        st.warning("No states available with current filters.")
        selected_state_for_district = None

with col2:
    if selected_state_for_district:
        # Filter for selected state
        state_data = filtered_df[
            filtered_df['state'] == selected_state_for_district.lower()
        ]
        
        # Group by district
        district_summary = state_data.groupby('district').agg({
            'pincode': 'nunique',
            'final_anomaly_score': ['mean', 'max'],
            'persistent_risk_zone': 'sum'
        }).reset_index()
        
        district_summary.columns = ['district', 'pincode_count', 'avg_score', 'max_score', 'persistent_count']
        district_summary['district_title'] = district_summary['district'].str.title()
        district_summary = district_summary.sort_values('pincode_count', ascending=False)
        
        st.write(f"**{len(district_summary)} districts** in {selected_state_for_district} with risk alerts:")
        
        # District table
        st.dataframe(
            district_summary[[
                'district_title', 'pincode_count', 'avg_score', 'max_score', 'persistent_count'
            ]].rename(columns={
                'district_title': 'District',
                'pincode_count': 'High-Risk Pincodes',
                'avg_score': 'Avg Anomaly Score',
                'max_score': 'Max Anomaly Score',
                'persistent_count': 'Persistent Zones'
            }),
            use_container_width=True,
            height=400
        )


# Pincode-Level Details
st.markdown("---")
st.subheader("📍 Pincode-Level Details")

# Select district for pincode view
if selected_state_for_district:
    available_districts = sorted(state_data['district'].unique())
    available_districts_titled = [d.title() for d in available_districts]
    
    if available_districts_titled:
        selected_district = st.selectbox(
            f"Select District in {selected_state_for_district}",
            options=available_districts_titled
        )
        
        # Filter for selected district
        district_data = state_data[
            state_data['district'] == selected_district.lower()
        ]
        
        # Display pincode details
        pincode_details = district_data[[
            'month', 'pincode', 'final_anomaly_score', 'risk_category',
            'high_risk_flag', 'persistent_risk_zone'
        ]].copy()
        
        pincode_details = pincode_details.rename(columns={
            'month': 'Month',
            'pincode': 'Pincode',
            'final_anomaly_score': 'Anomaly Score',
            'risk_category': 'Risk Category',
            'high_risk_flag': 'High Risk',
            'persistent_risk_zone': 'Persistent'
        })
        
        # Add reason codes if available
        if 'reason_codes' in district_data.columns:
            pincode_details['Reason Codes'] = district_data['reason_codes'].values
        
        st.write(f"**{len(pincode_details)} records** found in {selected_district} district:")
        
        # Color-code by risk category
        def highlight_risk(row):
            if row['Risk Category'] == 'Persistent Risk':
                return ['background-color: #ffcccc'] * len(row)
            elif row['Risk Category'] == 'High Risk':
                return ['background-color: #ffe6cc'] * len(row)
            elif row['Risk Category'] == 'Medium Risk':
                return ['background-color: #fff4cc'] * len(row)
            else:
                return [''] * len(row)
        
        st.dataframe(
            pincode_details.sort_values('Anomaly Score', ascending=False),
            use_container_width=True,
            height=400
        )
        
        # Scatter plot of pincodes
        fig_scatter = px.scatter(
            district_data,
            x='month',
            y='final_anomaly_score',
            color='risk_category',
            color_discrete_map=RISK_COLORS,
            size='final_anomaly_score',
            hover_data=['pincode', 'persistent_risk_zone'],
            title=f"Anomaly Score Timeline for {selected_district}, {selected_state_for_district}",
            labels={
                'final_anomaly_score': 'Anomaly Score',
                'month': 'Month',
                'risk_category': 'Risk Category'
            }
        )
        
        fig_scatter.update_layout(height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)


# Summary Statistics
st.markdown("---")
with st.expander("📊 Geographic Summary Statistics"):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("States with Alerts", filtered_df['state'].nunique())
    
    with col2:
        st.metric("Districts Affected", filtered_df['district'].nunique())
    
    with col3:
        st.metric("Total High-Risk Pincodes", filtered_df['pincode'].nunique())
    
    with col4:
        persistent_count = filtered_df[filtered_df['persistent_risk_zone'] == True]['pincode'].nunique()
        st.metric("Persistent Risk Zones", persistent_count)
