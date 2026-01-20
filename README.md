# 🛡️ UIDAI Aadhaar Early-Warning Web Dashboard

**⚡ Real-time monitoring system for Aadhaar system risks and early-warning alerts**

A comprehensive web application built with Streamlit that transforms the UIDAI Aadhaar analytics pipeline outputs into an interactive, policy-focused dashboard for decision-makers.

---

## 🎯 Overview

This dashboard provides UIDAI officials with: 

- **📊 Real-time KPI monitoring** - Track system health across 19,000+ pincodes
- **🗺️ Geographic risk visualization** - Identify high-risk states and districts
- **🚨 Early-warning watchlist** - Prioritize interventions for persistent risk zones
- **📈 Trend diagnostics** - Analyze OTP health and age-transition metrics
- **✅ Action planning** - Organize field interventions by type and priority

---

## 🏗️ Architecture

```
app/
├── 🚀 streamlit_app.py           # Main entry point
├── 📁 pages/                     # Multi-page app structure
│   ├── 1️⃣ 1_Overview.py         # KPI dashboard
│   ├── 2️⃣ 2_Geographic_View.py  # State/district maps
│   ├── 3️⃣ 3_Watchlist.py        # Early warning table
│   ├── 4️⃣ 4_Trend_Diagnostics.py # OHRS/ATGI analysis
│   └── 5️⃣ 5_Action_Planning.py  # Intervention tracker
└── 🔧 utils/                     # Helper modules
    ├── 📥 data_loader.py        # CSV loading with caching
    └── ⚙️ constants.py          # Configuration & thresholds
```

---

## 📊 Data Sources

The dashboard consumes outputs from the 4-phase analytics pipeline:

1. **📋 `Data/anomaly_results_phase3.csv`** (79,402 records)
   - 🎯 Final anomaly scores
   - 🚩 Risk flags (high-risk, persistent)
   - 🤖 Isolation Forest + LOF scores

2. **📋 `Data/features_phase2.csv`** (79,402 records)
   - 📱 OHRS (OTP Health Risk Score)
   - 👤 ATGI (Age-Transition Gap Index)
   - 📝 Enrollment and update metrics

3. **📋 `Data/early_warning_watchlist.csv`** (659 records)
   - ⭐ Curated high-priority cases
   - 🔍 Reason codes
   - 💡 Recommended interventions

---

## 🚀 Quick Start

### ✅ Prerequisites

- 🐍 Python 3.9 or higher
- 📂 CSV files from phases 1-4 in `Data/` directory

### 📦 Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the dashboard:**
   ```bash
   cd app
   streamlit run streamlit_app.py
   ```

3. **Access the application:**
   - 🌐 Open browser to `http://localhost:8501`
   - ⚡ Dashboard will automatically load data from `Data/` folder

---

## 📱 Page Navigation

### 1️⃣ Overview
**📊 Executive Command Center**
- 💳 **KPI Cards**:  Total pincodes, high-risk count, persistent zones, MoM trends
- 📈 **Monthly Trends**:  Stacked area chart of risk categories over time
- 🏆 **Top States**: Bar chart of states with most high-risk pincodes
- 🎯 **Risk Factors**: Pie chart of primary anomaly reasons
- 📝 **Executive Summary**: Auto-generated narrative report

### 2️⃣ Geographic View
**🗺️ Spatial Intelligence Hub**
- 🌡️ **State Heatmap**: Top 20 states by risk density (color-coded by avg anomaly score)
- 🔍 **District Drill-Down**: Select state → view district-level breakdown
- 📍 **Pincode Details**: District selection → table of specific pincodes with scores
- 🎛️ **Filters**: Month, risk category, state selection

### 3️⃣ Watchlist
**🚨 Early Warning Command Center**
- 📊 **Intervention Summary**: Cards showing pincode counts per action type
- 🔎 **Interactive Table**: Searchable, sortable watchlist with 657 high-priority entries
- 🔴 **Top 10 Highest-Risk**: Detailed cards for most critical pincodes
- 💾 **CSV Export**: Download filtered watchlist for field teams
- 🎚️ **Filters**: Search, month, risk category, action type, score range

### 4️⃣ Trend Diagnostics
**📈 Analytics Laboratory**
- 📊 **OHRS vs ATGI Trends**: Dual-axis line chart comparing monthly averages
- 📊 **Score Distribution**: Histogram with risk threshold markers
- 🔄 **Persistent vs New**:  Donut chart comparing risk zone types
- 🎯 **OHRS-ATGI Scatter**: Relationship analysis with color-coded anomaly scores
- 📊 **Feature Statistics**:  Descriptive statistics table
- 🔥 **Correlation Matrix**:  Heatmap of feature relationships

### 5️⃣ Action Planning
**🎯 Field Operations Planner**
- 📊 **Intervention Overview**: Bar chart of pincodes per action type
- 📑 **Tabbed Details**: Separate tab for each of 4 intervention types: 
  - 🎓 School & college biometric camps
  - 📱 Mobile update awareness drives
  - 🔐 OTP-relink facilitation
  - 🏢 Temporary Aadhaar counters
- ⭐ **Priority Tables**: Pincodes sorted by risk score within each action type
- 👥 **Resource Allocation**: Summary table for field team planning
- 🗺️ **Geographic Distribution**: Top 15 states by intervention load

---

## 🔍 Features

### 🎛️ Interactive Filtering
- 📅 **Month Selection**: View specific time periods
- 🌍 **Geographic Filters**: State/district dropdowns
- 🚦 **Risk Categories**: Multi-select for Low/Medium/High/Persistent
- 📏 **Score Range**: Slider for custom anomaly score thresholds
- 🔎 **Search**: Text search across state/district/pincode

### 💾 Data Export
- 📥 **CSV Downloads**: Every page supports CSV export
- 🎯 **Intervention Plans**: Download action-specific pincode lists
- 📊 **Resource Allocation**: Export full planning summary

### ⚡ Performance Optimization
- 🚀 **Caching**: Data loads cached for 1 hour (configurable)
- 🎲 **Sampling**: Large scatter plots use intelligent sampling
- ⏳ **Lazy Loading**: District/pincode dropdowns populate on-demand

---

## ⚙️ Configuration

Edit `app/utils/constants.py` to customize:

```python
# 🚦 Risk thresholds
LOW_RISK_THRESHOLD = 0.30
MEDIUM_RISK_THRESHOLD = 0.60
PERSISTENCE_THRESHOLD = 3  # consecutive months

# 🎨 Color scheme
RISK_COLORS = {
    'Low Risk': '#2ecc71',      # 🟢 Green
    'Medium Risk': '#f39c12',   # 🟡 Yellow
    'High Risk': '#e67e22',     # 🟠 Orange
    'Persistent Risk': '#e74c3c'  # 🔴 Red
}
```

---

## 🔄 Data Refresh Workflow

**📅 Monthly Update Process:**

1. **🔧 Run the analytics pipeline:**
   ```bash
   python phase1_data_pipeline.py      # ���� Data ingestion
   python phase2_feature_engineering.py # 🔬 Feature creation
   python phase3_anomaly_detection.py   # 🎯 Anomaly scoring
   python phase4_dashboard.py           # 📊 Static reports (optional)
   ```

2. ⚡ Dashboard auto-detects new CSV files (cached for 1 hour)

3. 🔄 To force immediate refresh:  Restart Streamlit app

---

## 📊 Success Metrics

**🌟 Current System Coverage:**
- **📍 19,463 pincodes** monitored across India
- **🗺️ 49 states** and **🏘️ 964 districts**
- **📅 10 months** of data (March-December 2025)
- **🔴 160 high-risk pincodes** (0.8% of total)
- **⚠️ 95 persistent risk zones** (≥3 consecutive months)

**⚡ Dashboard Performance:**
- ⏱️ Initial load time: ~3-5 seconds
- 🎯 Filter response:  <0.5 seconds
- 📊 Chart rendering: <1 second (Plotly)

---

## 🛡️ Privacy & Ethics

**🔒 Data Safety:**
- ✅ No individual-level data
- ✅ No Aadhaar numbers
- ✅ No personal identifiers
- ✅ Aggregate-only views
- ✅ Read-only operations

---

## 🐛 Troubleshooting

### ⚠️ Common Issues

**❌ "FileNotFoundError:  Data/anomaly_results_phase3.csv"**
- ✅ Solution: Run phases 1-3 pipeline first to generate CSV files
- 📂 Ensure working directory is project root (contains `Data/` folder)

**❌ "ModuleNotFoundError: No module named 'streamlit'"**
- ✅ Solution: `pip install -r requirements.txt`

**❌ Dashboard not updating after pipeline re-run**
- ✅ Solution: Restart Streamlit app or wait 1 hour for cache to expire
- 🔄 Or clear cache: Add `st.cache_data.clear()` button

**❌ Blank map or missing visualizations**
- ✅ Solution: Check filters - may have filtered out all data
- 🔄 Reset filters to default

---

## 🚢 Deployment Options

### 💻 Local (Development)
```bash
streamlit run app/streamlit_app.py
```

### ☁️ Streamlit Cloud (Free Hosting)
1. 📤 Push code to GitHub
2. 🔗 Connect repository to [share.streamlit.io](https://share.streamlit.io)
3. 🔐 Configure secrets for production data paths

### 🐳 Docker (Production)
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app/streamlit_app.py"]
```

### 🏢 Internal Server (UIDAI Intranet)
- 🌐 Deploy on organization's web server
- 🔐 Configure authentication layer
- ⏰ Schedule monthly data refresh via cron

---

## 📚 Technical Stack

- **🎨 Framework**: Streamlit 1.30+
- **📊 Visualization**: Plotly 5.18+
- **🔢 Data Processing**: Pandas 2.0+
- **🐍 Python**: 3.9+

---

## 👥 User Personas

**1️⃣ Policy Makers** 🎓
- 📄 Primary pages: Overview, Geographic View
- 💼 Use case: Monthly reviews, state-level trends

**2️⃣ State/District Coordinators** 👨‍💼
- 📄 Primary pages: Watchlist, Action Planning
- 🎯 Use case: Field intervention planning

**3️⃣ Technical Analysts** 🔬
- 📄 Primary pages:  Trend Diagnostics, all data exports
- 🔍 Use case: Root cause analysis, model validation

---

## 📖 Key Concepts

**📱 OHRS (OTP Health Risk Score)**
- 🎯 Measures OTP reachability decay
- 🔧 Components: Mobile update rate, volatility, spike ratio
- 📏 Range: 0-1 (lower is better)

**👤 ATGI (Age-Transition Gap Index)**
- 🎯 Quantifies biometric update delays for youth (5-17 years)
- 📊 Based on expected vs actual biometric update rates
- 📏 Range: 0-1 (lower is better)

**⚠️ Persistent Risk Zone**
- 🚨 Pincode flagged as high-risk for ≥3 consecutive months
- 🔴 Indicates sustained system stress
- ⭐ Highest intervention priority

**🎯 Anomaly Score**
- 🤖 Composite score: (Isolation Forest + LOF) / 2
- 📏 Normalized to 0-1 scale
- 🚦 Thresholds: <0.30 Low, 0.30-0.60 Medium, ≥0.60 High

---

## 🎓 Usage Examples

**📌 Example 1: Identify priority states for mobile update drives**
1. 🎯 Go to **Action Planning** page
2. 📱 Click "Mobile update awareness drives" tab
3. 📊 View "Top 5 States" chart
4. 💾 Download intervention plan CSV

**📌 Example 2: Track risk trends for specific district**
1. 🗺️ Go to **Geographic View** page
2. 🔽 Select state from dropdown
3. 📊 View district table, select target district
4. 📈 Review pincode timeline chart

**📌 Example 3: Generate monthly executive report**
1. 📊 Go to **Overview** page
2. 👀 Review KPI cards and executive summary
3. 📸 Take screenshots of charts for presentations
4. 💾 Export diagnostics data from **Trend Diagnostics** page

---

## 🔗 Related Documentation

- 📥 [Phase 1: Data Pipeline](../phase1_data_pipeline.py) - Data ingestion and harmonization
- 🔬 [Phase 2: Feature Engineering](../phase2_feature_engineering.py) - OHRS/ATGI calculation
- 🤖 [Phase 3: Anomaly Detection](../phase3_anomaly_detection.py) - ML model implementation
- 📊 [Phase 4: Static Dashboard](../phase4_dashboard. py) - Batch reporting system

---

## 📞 Support

For technical issues or feature requests: 
- ✅ Check existing filters and data availability
- 🔍 Review console logs for error messages
- ✔️ Verify CSV files are up-to-date and properly formatted

---

## 📄 License

🏛️ Internal UIDAI tool for policy analytics and operational monitoring. 

---

**📅 Last Updated**:  January 2026  
**🔖 Version**: Phase 5 (Web Dashboard)  
**👨‍💻 Author**: Policy Analytics Team

---

<div align="center">

### ⭐ Built with passion for better governance ⭐

**🛡️ Empowering UIDAI with Data-Driven Insights 🛡️**

</div>
