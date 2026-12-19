
from pathlib import Path
from textwrap import dedent

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
METRICS_DIR = BASE_DIR / "results" / "metrics"
PRIVACY_DIR = BASE_DIR / "results" / "privacy"

st.set_page_config(
    page_title="FRAUDSHIELD | Intelligence Centre",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DATA LOADING
# ============================================================

def load_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as error:
        st.error(f"Unable to load {path.name}: {error}")
    return pd.DataFrame()


global_metrics = load_csv(METRICS_DIR / "global_metrics.csv")
federated_rounds = load_csv(METRICS_DIR / "federated_rounds.csv")
cross_bank_alerts = load_csv(METRICS_DIR / "cross_bank_alerts.csv")
transaction_scores = load_csv(
    METRICS_DIR / "transaction_risk_scores.csv"
)
privacy = load_csv(PRIVACY_DIR / "privacy_risk_results.csv")

institution_data = {
    "Alpha": load_csv(METRICS_DIR / "alpha_metrics.csv"),
    "Beta": load_csv(METRICS_DIR / "beta_metrics.csv"),
    "Gamma": load_csv(METRICS_DIR / "gamma_metrics.csv"),
    "Delta": load_csv(METRICS_DIR / "delta_metrics.csv")
}


# ============================================================
# 3. SESSION STATE
# ============================================================

if "screen" not in st.session_state:
    st.session_state.screen = "landing"

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Network Overview"


# ============================================================
# 4. HTML RENDERER
# All custom HTML passes through this function.
# dedent prevents indented HTML from becoming code blocks.
# ============================================================

def render_html(content):
    st.html(dedent(content).strip())


# ============================================================
# 5. GLOBAL CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 80% 10%, #102B42 0%, transparent 30%),
        radial-gradient(circle at 10% 80%, #0A2634 0%, transparent 30%),
        #07111F;
    color: #EAF5FF;
}

header[data-testid="stHeader"] {
    background: rgba(7,17,31,0.92);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0B1929, #07111F);
    border-right: 1px solid #17364B;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

h1, h2, h3, h4 {
    color: #EAF5FF !important;
    font-weight: 800 !important;
}

p, label {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.section-label {
    color: #39D9E9;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 12px;
}

.landing-title {
    font-size: clamp(42px, 7vw, 76px);
    font-weight: 800;
    letter-spacing: -4px;
    color: #F1FAFF;
    line-height: 1.1;
}

.landing-title span {
    color: #35D9EF;
    text-shadow: 0 0 24px rgba(53,217,239,0.35);
}

.small-muted {
    color: #7893A9;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 20px;
}

.glass-card {
    background: linear-gradient(145deg, #142E42, #0A1929);
    border: 1px solid #1D4056;
    border-radius: 18px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.15);
}

.card-label {
    color: #91AFC3;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
}

.card-value {
    color: #EAFBFF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 12px;
}

.card-note {
    color: #48DCCD;
    font-size: 11px;
    margin-top: 5px;
}

.status-pill {
    display: inline-block;
    background: rgba(35,211,177,0.10);
    border: 1px solid #1E796D;
    border-radius: 30px;
    color: #45E3C8;
    padding: 7px 13px;
    font-size: 10px;
    letter-spacing: 1px;
    font-weight: 700;
}

div.stButton > button {
    width: 100%;
    border: 1px solid #1B3B52;
    border-radius: 12px;
    background: #102236;
    color: #BBD0E0;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 600;
    padding: 12px 14px;
    transition: all 0.2s ease;
}

div.stButton > button:hover {
    border-color: #35D9EF;
    color: white;
    background: #15344B;
    box-shadow: 0 0 15px rgba(53,217,239,0.12);
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #087E9B, #126B82);
    border: 1px solid #35D9EF;
    color: white;
}

div[data-testid="stMetric"] {
    background: #102236;
    border: 1px solid #1D4056;
    border-radius: 15px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #91AFC3;
}

div[data-testid="stMetricValue"] {
    color: #45DCEB;
}

[data-testid="stDataFrame"] {
    border: 1px solid #1D4056;
    border-radius: 12px;
}

.stSelectbox > div > div {
    background: #102236;
}

hr {
    border-color: #1A354A;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def heading(label, title, subtitle=None):
    render_html(f"""
    <div class="section-label">{label}</div>
    """)
    st.title(title)
    if subtitle:
        st.caption(subtitle)


def glass_card(label, value, note=""):
    render_html(f"""
    <div class="glass-card">
        <div class="card-label">{label}</div>
        <div class="card-value">{value}</div>
        <div class="card-note">{note}</div>
    </div>
    """)


def show_table(data):
    if data.empty:
        st.info("No data available yet. Run the relevant project script first.")
    else:
        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )


def find_column(data, candidates):
    if data.empty:
        return None

    lower_map = {str(c).lower(): c for c in data.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for column in data.columns:
        for candidate in candidates:
            if candidate.lower() in str(column).lower():
                return column

    return None


def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans",
            color="#BBD0E0"
        ),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )

    fig.update_xaxes(
        gridcolor="#1A354A",
        zerolinecolor="#1A354A"
    )

    fig.update_yaxes(
        gridcolor="#1A354A",
        zerolinecolor="#1A354A"
    )

    return fig


def metric_value(data, candidates, default="N/A"):
    column = find_column(data, candidates)

    if column is None or data.empty:
        return default

    value = data[column].iloc[0]

    if pd.isna(value):
        return default

    if isinstance(value, (int, float)):
        return f"{value:.3f}"

    return str(value)


# ============================================================
# 7. INTERACTIVE 3D NETWORK
# ============================================================

def make_network():

    names = [
        "Alpha",
        "Beta",
        "Gamma",
        "Delta",
        "GLOBAL MODEL"
    ]

    coordinates = {
        "Alpha": (-2, 1, 0),
        "Beta": (2, 1, 0),
        "Gamma": (-2, -1, 0),
        "Delta": (2, -1, 0),
        "GLOBAL MODEL": (0, 0, 2)
    }

    edge_x, edge_y, edge_z = [], [], []

    for bank in names[:4]:
        x1, y1, z1 = coordinates[bank]
        x2, y2, z2 = coordinates["GLOBAL MODEL"]

        edge_x.extend([x1, x2, None])
        edge_y.extend([y1, y2, None])
        edge_z.extend([z1, z2, None])

    edges = go.Scatter3d(
        x=edge_x,
        y=edge_y,
        z=edge_z,
        mode="lines",
        line=dict(color="#28C8DF", width=5),
        hoverinfo="none"
    )

    nodes = go.Scatter3d(
        x=[coordinates[n][0] for n in names],
        y=[coordinates[n][1] for n in names],
        z=[coordinates[n][2] for n in names],
        mode="markers+text",
        text=names,
        textposition="top center",
        marker=dict(
            size=[13, 13, 13, 13, 22],
            color=[
                "#22C9E8",
                "#22C9E8",
                "#22C9E8",
                "#22C9E8",
                "#35E4C2"
            ],
            line=dict(color="#FFFFFF", width=1),
            opacity=0.95
        ),
        hovertemplate="%{text}<extra></extra>"
    )

    fig = go.Figure(data=[edges, nodes])

    fig.update_layout(
        title="Collaborative Institution Network",
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        height=500,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans",
            color="#D9F5FF"
        ),
        margin=dict(l=0, r=0, t=50, b=0)
    )

    return fig


# ============================================================
# 8. LANDING PAGE
# ============================================================

if st.session_state.screen == "landing":

    render_html("""
    <div style="height:35px"></div>

    <div style="
        text-align:center;
        padding:35px 15px 20px 15px;
    ">
        <div style="
            font-size:76px;
            filter:drop-shadow(0 0 18px #25D5F0);
            margin-bottom:15px;
        ">🛡️</div>

        <div class="section-label">
            INTELLIGENT FRAUD DETECTION
        </div>

        <div class="landing-title">
            FRAUD<span>SHIELD</span>
        </div>

        <div style="
            width:75px;
            height:3px;
            background:#35D9EF;
            border-radius:10px;
            margin:20px auto;
            box-shadow:0 0 15px #35D9EF;
        "></div>

        <p style="
            font-size:15px;
            line-height:1.9;
            color:#AFC5D8;
        ">
            Privacy-Preserving Collaborative<br>
            Fraud Intelligence Network
        </p>

        <p class="small-muted">
            SMARTER COLLABORATION. SAFER TRANSACTIONS.
        </p>

        <div style="
            display:inline-block;
            margin-top:25px;
            border:1px solid #1D526A;
            border-radius:30px;
            padding:10px 22px;
            color:#44E6D7;
            font-size:11px;
            letter-spacing:1px;
            background:#0C1B2A;
        ">
            ● FOUR INSTITUTIONS · ONE COLLABORATIVE NETWORK
        </div>
    </div>
    """)

    st.markdown("")

    _, middle, _ = st.columns([1, 1.2, 1])

    with middle:
        if st.button(
            "🚀  ENTER INTELLIGENCE CENTRE",
            type="primary",
            use_container_width=True
        ):
            st.session_state.screen = "dashboard"
            st.rerun()

    st.markdown("")
    c1, c2, c3 = st.columns(3)

    with c1:
        glass_card(
            "LOCAL INTELLIGENCE",
            "04",
            "Independent institution models"
        )

    with c2:
        glass_card(
            "COLLABORATIVE LEARNING",
            "FEDAVG",
            "Shared global model"
        )

    with c3:
        glass_card(
            "PRIVACY EXPERIMENT",
            "ACTIVE",
            "Membership inference evaluation"
        )

    st.stop()


# ============================================================
# 9. SIDEBAR NAVIGATION
# ============================================================

pages = {
    "🌐  Network Overview": "Network Overview",
    "📊  Global Model Performance": "Global Model Performance",
    "🔄  Federated Learning": "Federated Learning",
    "🚨  Cross-Bank Fraud Alerts": "Cross-Bank Fraud Alerts",
    "🔍  Transaction Investigation": "Transaction Investigation",
    "🔐  Privacy Risk Analysis": "Privacy Risk Analysis",
    "🏗️  Architecture & Limitations": "Architecture & Limitations"
}

with st.sidebar:

    render_html("""
    <div style="
        padding:10px 5px 25px 5px;
        text-align:center;
    ">
        <div style="
            font-size:42px;
            filter:drop-shadow(0 0 12px #25D5F0);
        ">🛡️</div>

        <div style="
            font-size:23px;
            font-weight:800;
            letter-spacing:-1px;
            color:#EAF5FF;
        ">
            FRAUD<span style="color:#35D9EF">SHIELD</span>
        </div>

        <div style="
            color:#7893A9;
            font-size:9px;
            letter-spacing:2px;
            margin-top:5px;
        ">
            INTELLIGENCE CENTRE
        </div>
    </div>
    """)

    render_html("""
    <div class="section-label">NAVIGATION</div>
    """)

    for label, page_name in pages.items():

        if st.button(
            label,
            key=f"nav_{page_name}",
            type=(
                "primary"
                if st.session_state.selected_page == page_name
                else "secondary"
            ),
            use_container_width=True
        ):
            st.session_state.selected_page = page_name
            st.rerun()

    st.markdown("---")

    render_html("""
    <div style="
        background:#102236;
        border:1px solid #1D4056;
        padding:15px;
        border-radius:12px;
    ">
        <div style="
            color:#48DCCD;
            font-size:10px;
            letter-spacing:1px;
            font-weight:800;
        ">NETWORK STATUS</div>

        <div style="
            color:#EAF5FF;
            font-size:16px;
            font-weight:700;
            margin-top:8px;
        ">● DEMO ACTIVE</div>

        <div style="
            color:#7893A9;
            font-size:10px;
            margin-top:5px;
        ">4 simulated institutions connected</div>
    </div>
    """)

    st.markdown("")

    if st.button("← Back to Home", use_container_width=True):
        st.session_state.screen = "landing"
        st.rerun()


# ============================================================
# 10. MAIN HEADER
# ============================================================

render_html("""
<div style="
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding:8px 0 15px 0;
    border-bottom:1px solid #1A354A;
    margin-bottom:25px;
">
    <div>
        <div style="
            color:#48DCCD;
            font-size:10px;
            font-weight:800;
            letter-spacing:2px;
        ">FRAUD INTELLIGENCE PLATFORM</div>

        <div style="
            color:#EAF5FF;
            font-size:20px;
            font-weight:800;
        ">Collaborative Security Dashboard</div>
    </div>

    <div class="status-pill">
        ● SYSTEM ONLINE
    </div>
</div>
""")


# ============================================================
# 11. NETWORK OVERVIEW
# ============================================================

page = st.session_state.selected_page

if page == "Network Overview":

    heading(
        "NETWORK COMMAND CENTRE",
        "Network Overview",
        "Monitor the collaborative fraud intelligence ecosystem."
    )

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Institutions", 4, "Connected")

    with m2:
        st.metric(
            "Risk-scored transactions",
            f"{len(transaction_scores):,}"
        )

    with m3:
        st.metric("Cross-bank alerts", len(cross_bank_alerts))

    with m4:
        st.metric("Federated rounds", len(federated_rounds))

    st.markdown("")
    st.subheader("Collaborative Intelligence Network")

    st.plotly_chart(
        make_network(),
        use_container_width=True,
        key="network_3d"
    )

    st.subheader("Institution Intelligence")

    rows = []

    for bank, data in institution_data.items():
        rows.append({
            "Institution": bank,
            "Precision": metric_value(data, ["precision"]),
            "Recall": metric_value(data, ["recall"]),
            "F1 Score": metric_value(data, ["f1", "f1_score"]),
            "PR-AUC": metric_value(data, ["pr_auc", "average_precision"])
        })

    show_table(pd.DataFrame(rows))

    st.subheader("Intelligence Summary")

    c1, c2 = st.columns(2)

    with c1:
        glass_card(
            "LOCAL DETECTION",
            "4 MODELS",
            "Each institution trains locally"
        )

    with c2:
        glass_card(
            "GLOBAL INTELLIGENCE",
            "1 MODEL",
            "Federated model aggregation"
        )


# ============================================================
# 12. GLOBAL MODEL PERFORMANCE
# ============================================================

elif page == "Global Model Performance":

    heading(
        "MODEL INTELLIGENCE",
        "Global Model Performance",
        "Evaluation of the collaborative fraud detection model."
    )

    show_table(global_metrics)

    if not global_metrics.empty:

        metric_columns = [
            c for c in global_metrics.columns
            if any(
                word in str(c).lower()
                for word in ["precision", "recall", "f1", "pr_auc"]
            )
        ]

        if metric_columns:

            values = pd.to_numeric(
                global_metrics.iloc[0][metric_columns],
                errors="coerce"
            )

            fig = go.Figure(
                go.Bar(
                    x=metric_columns,
                    y=values,
                    text=[
                        f"{v:.3f}" if pd.notna(v) else "N/A"
                        for v in values
                    ],
                    textposition="outside",
                    marker_color=[
                        "#22C9E8",
                        "#35E4C2",
                        "#4B91E2",
                        "#9675E8"
                    ][:len(metric_columns)]
                )
            )

            fig.update_layout(
                title="Global Model Evaluation Metrics",
                yaxis_title="Score",
                yaxis_range=[0, 1.15]
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    else:
        st.info("Global metrics are not available yet.")


# ============================================================
# 13. FEDERATED LEARNING
# ============================================================

elif page == "Federated Learning":

    heading(
        "COLLABORATIVE TRAINING",
        "Federated Learning",
        "Local model training and global model aggregation."
    )

    if federated_rounds.empty:
        st.info("Federated learning results are not available yet.")
    else:

        show_table(federated_rounds)

        round_col = find_column(
            federated_rounds,
            ["round", "round_number"]
        )

        metric_cols = [
            c for c in federated_rounds.columns
            if any(
                word in str(c).lower()
                for word in ["precision", "recall", "f1", "loss"]
            )
        ]

        if round_col and metric_cols:

            fig = go.Figure()

            for column in metric_cols:
                fig.add_trace(
                    go.Scatter(
                        x=federated_rounds[round_col],
                        y=pd.to_numeric(
                            federated_rounds[column],
                            errors="coerce"
                        ),
                        mode="lines+markers",
                        name=str(column)
                    )
                )

            fig.update_layout(
                title="Federated Training Progress",
                xaxis_title="Training Round",
                yaxis_title="Metric Value"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    st.markdown("---")
    st.subheader("Federated Learning Workflow")

    steps = st.columns(4)

    workflow = [
        ("01", "Local Training", "Institutions train using local data."),
        ("02", "Model Updates", "Local model parameters are prepared."),
        ("03", "Aggregation", "The server averages model updates."),
        ("04", "Global Model", "Updated model is shared for evaluation.")
    ]

    for col, item in zip(steps, workflow):
        with col:
            glass_card(item[1], item[0], item[2])


# ============================================================
# 14. CROSS-BANK FRAUD ALERTS
# ============================================================

elif page == "Cross-Bank Fraud Alerts":

    heading(
        "SHARED FRAUD INTELLIGENCE",
        "Cross-Bank Fraud Alerts",
        "Identify suspicious entities appearing across institutions."
    )

    if cross_bank_alerts.empty:
        st.info("No cross-bank alert data available.")
    else:

        st.metric(
            "Detected cross-bank patterns",
            len(cross_bank_alerts)
        )

        show_table(cross_bank_alerts)

        bank_col = find_column(
            cross_bank_alerts,
            ["bank", "institution", "banks", "institutions"]
        )

        if bank_col:

            counts = (
                cross_bank_alerts[bank_col]
                .astype(str)
                .value_counts()
                .reset_index()
            )

            counts.columns = ["Institution", "Alert Count"]

            fig = px.bar(
                counts,
                x="Institution",
                y="Alert Count",
                title="Alert Distribution"
            )

            fig.update_traces(marker_color="#25C8DE")

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    st.markdown("---")

    glass_card(
        "CROSS-INSTITUTION DETECTION",
        "ACTIVE",
        "Pseudonymous identifiers are used in this demonstration."
    )


# ============================================================
# 15. TRANSACTION INVESTIGATION
# ============================================================

elif page == "Transaction Investigation":

    heading(
        "TRANSACTION MONITORING",
        "Transaction Investigation",
        "Explore model-generated transaction risk scores."
    )

    if transaction_scores.empty:

        st.info(
            "Transaction risk scores are not available. "
            "Run src/scoring.py first."
        )

    else:

        bank_col = find_column(
            transaction_scores,
            ["bank", "institution"]
        )

        risk_col = find_column(
            transaction_scores,
            ["predicted_risk", "risk"]
        )

        probability_col = find_column(
            transaction_scores,
            ["fraud_probability", "probability", "score"]
        )

        filtered = transaction_scores.copy()

        if bank_col:

            banks = ["All Institutions"] + sorted(
                filtered[bank_col].dropna().astype(str).unique().tolist()
            )

            selected_bank = st.selectbox(
                "Select Institution",
                banks
            )

            if selected_bank != "All Institutions":
                filtered = filtered[
                    filtered[bank_col].astype(str) == selected_bank
                ]

        st.metric(
            "Transactions displayed",
            f"{len(filtered):,}"
        )

        if risk_col:

            st.subheader("Predicted Risk Distribution")

            fig = px.histogram(
                filtered,
                x=risk_col,
                nbins=30,
                title="Transaction Risk Levels"
            )

            fig.update_traces(marker_color="#25C8DE")

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        if probability_col:

            st.subheader("Fraud Probability Distribution")

            fig = px.histogram(
                filtered,
                x=probability_col,
                nbins=30,
                title="Predicted Fraud Probability"
            )

            fig.update_traces(marker_color="#35D9C2")

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        st.subheader("Transaction Records")
        show_table(filtered.head(500))


# ============================================================
# 16. PRIVACY RISK ANALYSIS
# ============================================================

elif page == "Privacy Risk Analysis":

    heading(
        "PRIVACY AND SECURITY",
        "Privacy Risk Analysis",
        "Membership inference experiment and noise impact."
    )

    if privacy.empty:
        st.info(
            "Privacy experiment results are unavailable. "
            "Run src/privacy.py first."
        )

    else:

        show_table(privacy)

        noise_col = find_column(
            privacy,
            ["noise_sigma", "sigma", "noise"]
        )

        attack_col = find_column(
            privacy,
            [
                "attack_accuracy",
                "membership_inference_accuracy",
                "accuracy"
            ]
        )

        if noise_col and attack_col:

            st.subheader("Privacy Experiment")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=privacy[noise_col],
                    y=privacy[attack_col],
                    mode="lines+markers",
                    name="Attack Accuracy",
                    line=dict(color="#35D9EF", width=3)
                )
            )

            fig.add_hline(
                y=0.5,
                line_dash="dash",
                line_color="#F0A34A",
                annotation_text="Random guessing baseline"
            )

            fig.update_layout(
                title="Membership Inference Attack Accuracy",
                xaxis_title="Noise Level",
                yaxis_title="Attack Accuracy"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    st.markdown("---")
    st.subheader("Privacy Protection Components")

    p1, p2, p3 = st.columns(3)

    with p1:
        glass_card(
            "DATA SEPARATION",
            "LOCAL",
            "Raw transaction data remains institution-side."
        )

    with p2:
        glass_card(
            "MODEL SHARING",
            "UPDATES",
            "Model parameters are used for collaboration."
        )

    with p3:
        glass_card(
            "PRIVACY TESTING",
            "MIA",
            "Membership inference risk experiment."
        )

    st.warning(
        "Prototype limitation: adding noise to trained model weights "
        "is not a formal differential privacy guarantee. "
        "This experiment does not implement DP-SGD or an "
        "epsilon-delta privacy accountant."
    )


# ============================================================
# 17. ARCHITECTURE AND LIMITATIONS
# ============================================================

elif page == "Architecture & Limitations":

    heading(
        "SYSTEM DESIGN",
        "Architecture & Limitations",
        "How the FraudShield collaborative network operates."
    )

    st.subheader("System Workflow")

    workflow = [
        (
            "01",
            "Four Institutions",
            "Alpha, Beta, Gamma and Delta use separate simulated datasets."
        ),
        (
            "02",
            "Local Fraud Detection",
            "Each institution trains its own local fraud detection model."
        ),
        (
            "03",
            "Federated Aggregation",
            "Local model updates are aggregated into a global model."
        ),
        (
            "04",
            "Cross-Bank Intelligence",
            "Pseudonymous identifiers help identify shared suspicious patterns."
        ),
        (
            "05",
            "Privacy Evaluation",
            "A membership inference experiment evaluates privacy risk."
        ),
        (
            "06",
            "Investigation Dashboard",
            "Results and transaction risk scores are presented for investigation."
        )
    ]

    for number, title, description in workflow:

        render_html(f"""
        <div class="glass-card" style="
            min-height:80px;
            margin-bottom:12px;
            display:flex;
            align-items:center;
            gap:20px;
        ">
            <div style="
                color:#35D9EF;
                font-size:24px;
                font-weight:800;
                min-width:45px;
            ">{number}</div>

            <div>
                <div style="
                    color:#EAF5FF;
                    font-weight:800;
                    font-size:15px;
                ">{title}</div>

                <div style="
                    color:#91AFC3;
                    font-size:12px;
                    margin-top:5px;
                ">{description}</div>
            </div>
        </div>
        """)

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Component": [
            "Programming",
            "Machine Learning",
            "Federated Learning",
            "Data Processing",
            "Dashboard",
            "Visualization",
            "Privacy Experiment"
        ],
        "Technology": [
            "Python",
            "Scikit-learn / NumPy",
            "Custom FedAvg simulation",
            "Pandas / NumPy",
            "Streamlit",
            "Plotly",
            "Membership Inference Experiment"
        ]
    })

    show_table(technologies)

    st.subheader("Assumptions and Limitations")

    limitations = [
        "The four institutions are simulated using partitions of one Kaggle dataset.",
        "Federated learning is demonstrated using a centralized Python simulation.",
        "The current aggregation implementation is not cryptographic secure aggregation.",
        "Cross-bank matching uses pseudonymous synthetic demonstration events, not formal private set intersection.",
        "The privacy experiment does not provide a formal differential privacy guarantee.",
        "Prototype results should not be interpreted as production banking performance."
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.info(
        "FraudShield is a hackathon prototype demonstrating "
        "privacy-aware collaborative fraud intelligence."
    )


# ============================================================
# 18. FOOTER
# ============================================================

st.markdown("---")

render_html("""
<div style="
    text-align:center;
    color:#66849A;
    font-size:10px;
    letter-spacing:1px;
    padding:12px;
">
    🛡️ FRAUDSHIELD · PRIVACY-PRESERVING COLLABORATIVE FRAUD INTELLIGENCE
    <br><br>
    SMARTER COLLABORATION. SAFER TRANSACTIONS.
</div>
""")
