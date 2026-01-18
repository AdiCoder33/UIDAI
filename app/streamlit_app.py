"""
UIDAI Aadhaar Early-Warning Dashboard
Main Streamlit Application Entry Point

This web application provides UIDAI decision-makers with real-time monitoring
of Aadhaar system risks, anomaly detection, and intervention recommendations.

Author: Policy Analytics Team
Date: January 2026
"""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.utils.constants import APP_TITLE, APP_ICON, LAYOUT, SIDEBAR_STATE
from app.utils.data_loader import get_data_freshness


# Page configuration
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=LAYOUT,
    initial_sidebar_state=SIDEBAR_STATE
)


def main():
    """Main application entry point."""
    
    # Header
    st.title(f"{APP_ICON} {APP_TITLE}")
    st.markdown("**Real-time monitoring of Aadhaar system risks and early-warning alerts**")
    st.markdown("---")
    
    # Welcome message
    st.markdown("""
    ### Welcome to the UIDAI Early-Warning System
    
    This dashboard provides actionable insights for proactive intervention in high-risk zones:
    
    **📊 Overview** - Monitor key performance indicators and system-wide trends  
    **🗺️ Geographic View** - Identify high-risk states and districts on interactive maps  
    **⚠️ Watchlist** - Review early-warning alerts and prioritize interventions  
    **📈 Trend Diagnostics** - Analyze OTP health and age-transition metrics  
    **🎯 Action Planning** - Plan targeted interventions by action type
    
    👈 **Select a page from the sidebar to begin**
    """)
    
    # Data freshness indicator
    st.markdown("---")
    st.subheader("📅 Data Status")
    
    try:
        freshness = get_data_freshness()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Total Records",
                value=f"{freshness['total_records']:,}"
            )
        
        with col2:
            st.metric(
                label="Watchlist Entries",
                value=f"{freshness['watchlist_count']:,}"
            )
        
        with col3:
            st.metric(
                label="Months Covered",
                value=freshness['months_covered']
            )
        
        with col4:
            st.metric(
                label="Latest Data",
                value=freshness['latest_month'] if freshness['latest_month'] else "N/A"
            )
        
        st.success("✅ Data loaded successfully. System ready for analysis.")
        
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        st.info("Please ensure CSV files are in the Data/ directory.")
    
    # Quick start guide
    st.markdown("---")
    with st.expander("ℹ️ Quick Start Guide"):
        st.markdown("""
        **For Policy Makers:**
        1. Start with **Overview** page for high-level KPIs
        2. Check **Geographic View** to identify priority states
        3. Review **Watchlist** for immediate action items
        
        **For State Coordinators:**
        1. Go to **Watchlist** page
        2. Search for your state/district
        3. Export intervention plan via CSV download
        
        **For Technical Analysts:**
        1. Use **Trend Diagnostics** for feature-level analysis
        2. Explore **Action Planning** for resource allocation
        3. Apply filters to drill down into specific regions
        
        **Data Refresh:**
        - Dashboard automatically caches data for 1 hour
        - Re-run monthly after phase1-4 pipeline execution
        - To manually refresh, restart the Streamlit app
        """)
    
    # Footer
    st.markdown("---")
    st.caption(f"UIDAI Aadhaar Analytics Pipeline | Phase 5: Web Dashboard | Last updated: {freshness.get('latest_month', 'Unknown')}")


if __name__ == "__main__":
    main()
