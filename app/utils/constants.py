"""
Constants and configuration for UIDAI Aadhaar Dashboard
"""

# Risk thresholds (from phase4_dashboard.py)
LOW_RISK_THRESHOLD = 0.30
MEDIUM_RISK_THRESHOLD = 0.60
PERSISTENCE_THRESHOLD = 3  # consecutive months

# File paths (relative to app directory - need to go up one level)
ANOMALY_RESULTS_FILE = "../Data/anomaly_results_phase3.csv"
FEATURES_FILE = "../Data/features_phase2.csv"
WATCHLIST_FILE = "../Data/early_warning_watchlist.csv"

# Action mapping (from phase4_dashboard.py)
ACTION_MAPPING = {
    "High age-transition delay": "School & college biometric camps",
    "Unusual biometric update gap": "School & college biometric camps",
    "Sudden mobile update volatility": "Mobile update awareness drives",
    "Mobile update spike detected": "Mobile update awareness drives",
    "High adult dependency": "OTP-relink facilitation",
    "Elevated OTP decay risk": "Mobile update awareness drives",
    "Multi-factor anomaly": "Temporary Aadhaar counters"
}

# Color scheme for risk categories
RISK_COLORS = {
    'Low Risk': '#2ecc71',      # Green
    'Medium Risk': '#f39c12',   # Yellow/Orange
    'High Risk': '#e67e22',     # Orange
    'Persistent Risk': '#e74c3c'  # Red
}

# Dashboard configuration
APP_TITLE = "UIDAI Aadhaar Early-Warning Dashboard"
APP_ICON = "🔔"
LAYOUT = "wide"
SIDEBAR_STATE = "expanded"
