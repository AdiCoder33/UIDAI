"""
Page 3: Early-Warning Watchlist
Interactive table of high-priority intervention zones
"""

import streamlit as st
import pandas as pd
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.utils.data_loader import load_all_data, filter_unknown_codes
from app.utils.constants import RISK_COLORS


st.set_page_config(page_title="Watchlist - UIDAI Dashboard", page_icon="⚠️", layout="wide")

st.title("⚠️ Early-Warning Watchlist")
st.markdown("**High-priority pincodes requiring immediate intervention**")
st.markdown("---")


# Load data
anomaly_df, features_df, watchlist_df = load_all_data()

# Filter unknown codes
watchlist_clean = filter_unknown_codes(watchlist_df)


# Action Summary Cards
st.subheader("🎯 Intervention Summary")

if 'recommended_action' in watchlist_clean.columns:
    action_summary = watchlist_clean['recommended_action'].value_counts()
    
    # Create columns for action cards
    num_actions = len(action_summary)
    if num_actions > 0:
        cols = st.columns(min(num_actions, 4))
        
        for idx, (action, count) in enumerate(action_summary.items()):
            with cols[idx % 4]:
                if action and str(action) != 'nan' and action != '':
                    st.metric(
                        label=action,
                        value=f"{count} pincodes"
                    )
                else:
                    st.metric(
                        label="No Action Specified",
                        value=f"{count} pincodes"
                    )
    
    st.markdown("---")


# Sidebar Filters
st.sidebar.header("🔍 Filters")

# Search box
search_query = st.sidebar.text_input(
    "Search State/District/Pincode",
    placeholder="Type to search..."
).lower()

# Month filter
if 'month' in watchlist_clean.columns:
    months_available = sorted(watchlist_clean['month'].unique(), reverse=True)
    selected_months_watch = st.sidebar.multiselect(
        "Select Month(s)",
        options=months_available,
        default=months_available
    )
else:
    selected_months_watch = []

# Risk category filter
if 'risk_category' in watchlist_clean.columns:
    risk_cats = watchlist_clean['risk_category'].unique()
    selected_risk_cats = st.sidebar.multiselect(
        "Risk Category",
        options=sorted(risk_cats),
        default=list(risk_cats)
    )
else:
    selected_risk_cats = []

# Action filter
if 'recommended_action' in watchlist_clean.columns:
    actions = [a for a in watchlist_clean['recommended_action'].unique() if a and str(a) != 'nan']
    selected_actions = st.sidebar.multiselect(
        "Recommended Action",
        options=sorted(actions),
        default=actions
    )
else:
    selected_actions = []

# Anomaly score range
if 'final_anomaly_score' in watchlist_clean.columns:
    score_min = float(watchlist_clean['final_anomaly_score'].min())
    score_max = float(watchlist_clean['final_anomaly_score'].max())
    
    score_range = st.sidebar.slider(
        "Anomaly Score Range",
        min_value=score_min,
        max_value=score_max,
        value=(score_min, score_max),
        step=0.01
    )
else:
    score_range = (0.0, 1.0)


# Apply filters
filtered_watchlist = watchlist_clean.copy()

# Search filter
if search_query:
    mask = (
        filtered_watchlist['state'].str.lower().str.contains(search_query, na=False) |
        filtered_watchlist['district'].str.lower().str.contains(search_query, na=False) |
        filtered_watchlist['pincode'].astype(str).str.contains(search_query, na=False)
    )
    filtered_watchlist = filtered_watchlist[mask]

# Month filter
if selected_months_watch and 'month' in filtered_watchlist.columns:
    filtered_watchlist = filtered_watchlist[filtered_watchlist['month'].isin(selected_months_watch)]

# Risk category filter
if selected_risk_cats and 'risk_category' in filtered_watchlist.columns:
    filtered_watchlist = filtered_watchlist[filtered_watchlist['risk_category'].isin(selected_risk_cats)]

# Action filter
if selected_actions and 'recommended_action' in filtered_watchlist.columns:
    filtered_watchlist = filtered_watchlist[filtered_watchlist['recommended_action'].isin(selected_actions)]

# Score range filter
if 'final_anomaly_score' in filtered_watchlist.columns:
    filtered_watchlist = filtered_watchlist[
        (filtered_watchlist['final_anomaly_score'] >= score_range[0]) &
        (filtered_watchlist['final_anomaly_score'] <= score_range[1])
    ]


# Display watchlist table
st.subheader(f"📋 Watchlist Entries ({len(filtered_watchlist)} records)")

if len(filtered_watchlist) > 0:
    # Prepare display dataframe
    display_df = filtered_watchlist.copy()
    
    # Format columns for display
    display_columns = []
    rename_map = {}
    
    if 'month' in display_df.columns:
        display_columns.append('month')
        rename_map['month'] = 'Month'
    
    if 'state' in display_df.columns:
        display_df['state'] = display_df['state'].str.title()
        display_columns.append('state')
        rename_map['state'] = 'State'
    
    if 'district' in display_df.columns:
        display_df['district'] = display_df['district'].str.title()
        display_columns.append('district')
        rename_map['district'] = 'District'
    
    if 'pincode' in display_df.columns:
        display_columns.append('pincode')
        rename_map['pincode'] = 'Pincode'
    
    if 'final_anomaly_score' in display_df.columns:
        display_columns.append('final_anomaly_score')
        rename_map['final_anomaly_score'] = 'Anomaly Score'
    
    if 'risk_category' in display_df.columns:
        display_columns.append('risk_category')
        rename_map['risk_category'] = 'Risk Category'
    
    if 'watchlist_reason' in display_df.columns:
        display_columns.append('watchlist_reason')
        rename_map['watchlist_reason'] = 'Watchlist Reason'
    
    if 'reason_codes' in display_df.columns:
        display_columns.append('reason_codes')
        rename_map['reason_codes'] = 'Reason Codes'
    
    if 'recommended_action' in display_df.columns:
        display_columns.append('recommended_action')
        rename_map['recommended_action'] = 'Recommended Action'
    
    # Select and rename columns
    display_df = display_df[display_columns].rename(columns=rename_map)
    
    # Sort by anomaly score (descending)
    if 'Anomaly Score' in display_df.columns:
        display_df = display_df.sort_values('Anomaly Score', ascending=False)
    
    # Display dataframe with formatting
    st.dataframe(
        display_df,
        use_container_width=True,
        height=500,
        column_config={
            "Anomaly Score": st.column_config.NumberColumn(
                "Anomaly Score",
                format="%.3f",
                help="Final anomaly score (0-1)"
            ),
            "Reason Codes": st.column_config.TextColumn(
                "Reason Codes",
                width="large",
                help="Detected anomaly patterns"
            )
        }
    )
    
    # Download button
    st.markdown("---")
    
    csv_data = display_df.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="📥 Download Watchlist as CSV",
        data=csv_data,
        file_name=f"uidai_watchlist_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True
    )
    
else:
    st.warning("No records match the current filters. Please adjust your filter criteria.")


# Top 10 Highest Risk Pincodes
st.markdown("---")
st.subheader("🚨 Top 10 Highest-Risk Pincodes")

if len(filtered_watchlist) > 0 and 'final_anomaly_score' in filtered_watchlist.columns:
    top_10 = filtered_watchlist.nlargest(10, 'final_anomaly_score')
    
    # Create a formatted display
    for idx, (_, row) in enumerate(top_10.iterrows(), 1):
        with st.container():
            col1, col2, col3 = st.columns([1, 2, 2])
            
            with col1:
                st.markdown(f"### #{idx}")
                st.markdown(f"**Score: {row['final_anomaly_score']:.3f}**")
            
            with col2:
                st.markdown("**Location**")
                location_parts = []
                if 'pincode' in row:
                    location_parts.append(f"Pincode: {row['pincode']}")
                if 'district' in row:
                    location_parts.append(f"District: {str(row['district']).title()}")
                if 'state' in row:
                    location_parts.append(f"State: {str(row['state']).title()}")
                st.markdown("<br>".join(location_parts), unsafe_allow_html=True)
            
            with col3:
                st.markdown("**Details**")
                if 'risk_category' in row:
                    risk_color = RISK_COLORS.get(row['risk_category'], '#000000')
                    st.markdown(f"<span style='color:{risk_color}; font-weight:bold'>{row['risk_category']}</span>", unsafe_allow_html=True)
                
                if 'recommended_action' in row and row['recommended_action'] and str(row['recommended_action']) != 'nan':
                    st.markdown(f"**Action:** {row['recommended_action']}")
                
                if 'reason_codes' in row and row['reason_codes'] and str(row['reason_codes']) != 'nan':
                    reasons = str(row['reason_codes']).split(';')
                    st.markdown(f"**Reasons:** {reasons[0][:50]}{'...' if len(reasons[0]) > 50 else ''}")
            
            st.markdown("---")


# Statistics
with st.expander("📊 Watchlist Statistics"):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Entries", len(filtered_watchlist))
    
    with col2:
        if 'risk_category' in filtered_watchlist.columns:
            persistent = len(filtered_watchlist[filtered_watchlist['risk_category'] == 'Persistent Risk'])
            st.metric("Persistent Risk", persistent)
        else:
            st.metric("Persistent Risk", "N/A")
    
    with col3:
        if 'state' in filtered_watchlist.columns:
            st.metric("States Affected", filtered_watchlist['state'].nunique())
        else:
            st.metric("States Affected", "N/A")
    
    with col4:
        if 'final_anomaly_score' in filtered_watchlist.columns:
            avg_score = filtered_watchlist['final_anomaly_score'].mean()
            st.metric("Avg Anomaly Score", f"{avg_score:.3f}")
        else:
            st.metric("Avg Anomaly Score", "N/A")
