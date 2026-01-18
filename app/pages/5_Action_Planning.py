"""
Page 5: Action Planning
Intervention recommendations organized by action type
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from app.utils.data_loader import load_all_data, filter_unknown_codes
from app.utils.constants import RISK_COLORS


st.set_page_config(page_title="Action Planning - UIDAI Dashboard", page_icon="🎯", layout="wide")

st.title("🎯 Action Planning & Intervention Tracker")
st.markdown("**Organize field interventions by action type and geographic priority**")
st.markdown("---")


# Load data
anomaly_df, features_df, watchlist_df = load_all_data()

# Filter unknown codes
watchlist_clean = filter_unknown_codes(watchlist_df)


# Action type overview
st.subheader("📊 Intervention Overview")

if 'recommended_action' in watchlist_clean.columns:
    action_counts = watchlist_clean['recommended_action'].value_counts()
    
    # Remove empty/null actions
    action_counts = action_counts[action_counts.index.notna()]
    action_counts = action_counts[action_counts.index != '']
    
    # Create columns for overview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Bar chart of action types
        action_df = action_counts.reset_index()
        action_df.columns = ['Action Type', 'Pincode Count']
        
        fig_actions = px.bar(
            action_df,
            x='Pincode Count',
            y='Action Type',
            orientation='h',
            color='Pincode Count',
            color_continuous_scale='Oranges',
            title="Pincodes Requiring Intervention by Action Type",
            text='Pincode Count'
        )
        
        fig_actions.update_traces(texttemplate='%{text}', textposition='outside')
        fig_actions.update_layout(
            height=300,
            showlegend=False,
            yaxis={'categoryorder': 'total ascending'}
        )
        
        st.plotly_chart(fig_actions, use_container_width=True)
    
    with col2:
        st.markdown("**Total Interventions Needed**")
        st.metric("Pincodes Requiring Action", len(watchlist_clean))
        st.metric("Action Types", len(action_counts))
        
        if 'state' in watchlist_clean.columns:
            st.metric("States Affected", watchlist_clean['state'].nunique())

st.markdown("---")


# Action-specific tabs
st.subheader("🗂️ Intervention Details by Action Type")

if 'recommended_action' in watchlist_clean.columns and len(action_counts) > 0:
    # Create tabs for each action type
    action_types = [a for a in action_counts.index if a and str(a) != 'nan']
    
    tabs = st.tabs(action_types)
    
    for tab, action_type in zip(tabs, action_types):
        with tab:
            # Filter data for this action type
            action_data = watchlist_clean[watchlist_clean['recommended_action'] == action_type].copy()
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Pincodes", len(action_data))
            
            with col2:
                if 'state' in action_data.columns:
                    st.metric("States", action_data['state'].nunique())
            
            with col3:
                if 'district' in action_data.columns:
                    st.metric("Districts", action_data['district'].nunique())
            
            with col4:
                if 'final_anomaly_score' in action_data.columns:
                    avg_score = action_data['final_anomaly_score'].mean()
                    st.metric("Avg Risk Score", f"{avg_score:.3f}")
            
            st.markdown("---")
            
            # Top 5 affected states
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown(f"**Top 5 States Requiring '{action_type}'**")
                
                if 'state' in action_data.columns:
                    state_counts = action_data['state'].value_counts().head(5).reset_index()
                    state_counts.columns = ['State', 'Pincode Count']
                    state_counts['State'] = state_counts['State'].str.title()
                    
                    fig_states = px.bar(
                        state_counts,
                        x='Pincode Count',
                        y='State',
                        orientation='h',
                        color='Pincode Count',
                        color_continuous_scale='Reds',
                        text='Pincode Count'
                    )
                    
                    fig_states.update_traces(texttemplate='%{text}', textposition='outside')
                    fig_states.update_layout(
                        height=250,
                        showlegend=False,
                        yaxis={'categoryorder': 'total ascending'}
                    )
                    
                    st.plotly_chart(fig_states, use_container_width=True)
            
            with col2:
                st.markdown(f"**Risk Category Breakdown**")
                
                if 'risk_category' in action_data.columns:
                    risk_breakdown = action_data['risk_category'].value_counts().reset_index()
                    risk_breakdown.columns = ['Risk Level', 'Count']
                    
                    fig_risk = px.pie(
                        risk_breakdown,
                        values='Count',
                        names='Risk Level',
                        color='Risk Level',
                        color_discrete_map=RISK_COLORS
                    )
                    
                    fig_risk.update_traces(textposition='inside', textinfo='percent+label')
                    fig_risk.update_layout(height=250, showlegend=False)
                    
                    st.plotly_chart(fig_risk, use_container_width=True)
            
            st.markdown("---")
            
            # Priority pincode table
            st.markdown(f"**Priority Pincodes for '{action_type}' (Sorted by Risk Score)**")
            
            # Prepare display dataframe
            display_cols = []
            rename_map = {}
            
            if 'month' in action_data.columns:
                display_cols.append('month')
                rename_map['month'] = 'Month'
            
            if 'state' in action_data.columns:
                action_data['state'] = action_data['state'].str.title()
                display_cols.append('state')
                rename_map['state'] = 'State'
            
            if 'district' in action_data.columns:
                action_data['district'] = action_data['district'].str.title()
                display_cols.append('district')
                rename_map['district'] = 'District'
            
            if 'pincode' in action_data.columns:
                display_cols.append('pincode')
                rename_map['pincode'] = 'Pincode'
            
            if 'final_anomaly_score' in action_data.columns:
                display_cols.append('final_anomaly_score')
                rename_map['final_anomaly_score'] = 'Risk Score'
            
            if 'risk_category' in action_data.columns:
                display_cols.append('risk_category')
                rename_map['risk_category'] = 'Risk Level'
            
            if 'reason_codes' in action_data.columns:
                display_cols.append('reason_codes')
                rename_map['reason_codes'] = 'Reason Codes'
            
            display_df = action_data[display_cols].rename(columns=rename_map)
            
            # Sort by risk score
            if 'Risk Score' in display_df.columns:
                display_df = display_df.sort_values('Risk Score', ascending=False)
            
            st.dataframe(
                display_df,
                use_container_width=True,
                height=400,
                column_config={
                    "Risk Score": st.column_config.NumberColumn(
                        "Risk Score",
                        format="%.3f"
                    )
                }
            )
            
            # Download button for this action type
            csv_data = display_df.to_csv(index=False).encode('utf-8')
            
            st.download_button(
                label=f"📥 Download '{action_type}' Intervention Plan",
                data=csv_data,
                file_name=f"intervention_{action_type.replace(' ', '_').lower()}_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key=f"download_{action_type}",
                use_container_width=True
            )

else:
    st.warning("No recommended actions found in the watchlist dataset.")


# Resource Allocation Planner
st.markdown("---")
st.subheader("📋 Resource Allocation Summary")

st.info("""
Use this summary to plan field team deployment and resource allocation across intervention types.
Each action type may require different resources (mobile vans, biometric equipment, staff, etc.).
""")

if 'recommended_action' in watchlist_clean.columns and len(action_counts) > 0:
    # Create resource planning table
    resource_summary = []
    
    for action_type in action_types:
        action_subset = watchlist_clean[watchlist_clean['recommended_action'] == action_type]
        
        resource_summary.append({
            'Intervention Type': action_type,
            'Pincodes': len(action_subset),
            'States': action_subset['state'].nunique() if 'state' in action_subset.columns else 0,
            'Districts': action_subset['district'].nunique() if 'district' in action_subset.columns else 0,
            'Avg Risk Score': action_subset['final_anomaly_score'].mean() if 'final_anomaly_score' in action_subset.columns else 0,
            'Persistent Zones': (action_subset['risk_category'] == 'Persistent Risk').sum() if 'risk_category' in action_subset.columns else 0
        })
    
    resource_df = pd.DataFrame(resource_summary)
    resource_df = resource_df.sort_values('Pincodes', ascending=False)
    
    # Format for display
    resource_df['Avg Risk Score'] = resource_df['Avg Risk Score'].round(3)
    
    st.dataframe(
        resource_df,
        use_container_width=True,
        height=300,
        column_config={
            "Intervention Type": st.column_config.TextColumn(
                "Intervention Type",
                width="large"
            ),
            "Avg Risk Score": st.column_config.NumberColumn(
                "Avg Risk Score",
                format="%.3f"
            )
        }
    )
    
    # Download full resource plan
    st.markdown("---")
    
    csv_full = resource_df.to_csv(index=False).encode('utf-8')
    
    st.download_button(
        label="📥 Download Complete Resource Allocation Plan",
        data=csv_full,
        file_name=f"resource_allocation_plan_{pd.Timestamp.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True
    )


# Geographic heat map for all interventions
st.markdown("---")
st.subheader("🗺️ Geographic Distribution of All Interventions")

if 'state' in watchlist_clean.columns:
    state_intervention_summary = watchlist_clean.groupby('state').agg({
        'pincode': 'nunique',
        'recommended_action': lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown'
    }).reset_index()
    
    state_intervention_summary.columns = ['State', 'Total Pincodes', 'Primary Intervention']
    state_intervention_summary['State'] = state_intervention_summary['State'].str.title()
    state_intervention_summary = state_intervention_summary.sort_values('Total Pincodes', ascending=False)
    
    fig_geo = px.bar(
        state_intervention_summary.head(15),
        x='Total Pincodes',
        y='State',
        orientation='h',
        color='Primary Intervention',
        title="Top 15 States by Intervention Load",
        text='Total Pincodes',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    
    fig_geo.update_traces(texttemplate='%{text}', textposition='outside')
    fig_geo.update_layout(
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    st.plotly_chart(fig_geo, use_container_width=True)
