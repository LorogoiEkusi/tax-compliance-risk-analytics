from pathlib import Path
from datetime import datetime
import math
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitoring.batch_monitor import monitor_batch

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "isolation_forest_tax_risk.joblib"

st.set_page_config(
    page_title="Transaction Risk Insights | BAN6800",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#11233B"
TEAL = "#0097A7"
CYAN = "#51BEC7"
GOLD = "#EFAE49"
RED = "#BE4646"
MUTED = "#66778A"

st.markdown("""
<style>
    .stApp { background: #F4F7FA; }
    [data-testid="stSidebar"] { background: #11233B; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    .hero { background: linear-gradient(115deg,#11233B,#14566A); padding: 1.5rem 1.8rem;
            border-radius: 16px; color: white; margin-bottom: 1rem; }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #D8E7EF; margin: .45rem 0 0 0; }
    .notice { background: #FFF5E7; border-left: 5px solid #EFAE49; padding: .8rem 1rem;
              border-radius: 8px; color: #503B1D; margin: .6rem 0 1rem 0; }
    .small-muted { color: #66778A; font-size: .88rem; }
    div[data-testid="stMetric"] { background: white; padding: 1rem; border-radius: 12px;
                                  border: 1px solid #E2E8EF; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    artifact = joblib.load(MODEL_PATH)
    required = {"model", "scaler", "feature_names", "model_name"}
    missing = required.difference(artifact.keys())
    if missing:
        raise KeyError(f"Model artifact is missing keys: {sorted(missing)}")
    return artifact

def signed_log(value):
    return np.sign(value) * np.log1p(np.abs(value))

def make_features(df, feature_names):
    required = [
        "Quantity", "Price", "InvoiceLineCount", "InvoiceTotalQuantity",
        "InvoiceTotalValue", "InvoiceDate"
    ]
    absent = [c for c in required if c not in df.columns]
    if absent:
        raise ValueError("Missing required columns: " + ", ".join(absent))

    x = df.copy()
    x["InvoiceDate"] = pd.to_datetime(x["InvoiceDate"], errors="coerce")
    if x["InvoiceDate"].isna().any():
        raise ValueError("InvoiceDate contains invalid or blank dates. Use values such as 2011-04-05 10:30:00.")
    for col in ["Quantity", "Price", "InvoiceLineCount", "InvoiceTotalQuantity", "InvoiceTotalValue"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    if x[["Quantity", "Price", "InvoiceLineCount", "InvoiceTotalQuantity", "InvoiceTotalValue"]].isna().any().any():
        raise ValueError("Numeric input columns contain missing or non-numeric values.")
    if (x["InvoiceLineCount"] < 1).any():
        raise ValueError("InvoiceLineCount must be at least 1.")

    d = x["InvoiceDate"]
    hour, dow, month, dom = d.dt.hour, d.dt.weekday, d.dt.month, d.dt.day
    q, p = x["Quantity"], x["Price"]
    line_value = q * p
    features = pd.DataFrame({
        "Quantity": signed_log(q),
        "Price": signed_log(p),
        "Line_Value": signed_log(line_value),
        "IsWeekend": (dow >= 5).astype(int),
        "InvoiceLineCount": x["InvoiceLineCount"],
        "InvoiceTotalQuantity": signed_log(x["InvoiceTotalQuantity"]),
        "InvoiceTotalValue": signed_log(x["InvoiceTotalValue"]),
        "Hour_sin": np.sin(2*np.pi*hour/24),
        "Hour_cos": np.cos(2*np.pi*hour/24),
        "DayOfWeek_sin": np.sin(2*np.pi*dow/7),
        "DayOfWeek_cos": np.cos(2*np.pi*dow/7),
        "Month_sin": np.sin(2*np.pi*(month-1)/12),
        "Month_cos": np.cos(2*np.pi*(month-1)/12),
        "DayOfMonth_sin": np.sin(2*np.pi*(dom-1)/31),
        "DayOfMonth_cos": np.cos(2*np.pi*(dom-1)/31),
    })
    return features.loc[:, feature_names]

def score_rows(df, artifact):
    features = make_features(df, artifact["feature_names"])
    scaled = artifact["scaler"].transform(features)
    pred = artifact["model"].predict(scaled)
    anomaly_score = artifact["model"].score_samples(scaled)
    decision = artifact["model"].decision_function(scaled)
    result = df.copy()
    result["ModelFlag"] = np.where(pred == -1, "Flagged for review", "No anomaly detected")
    result["AnomalyScore"] = anomaly_score
    result["DecisionScore"] = decision
    result["ReviewFlag"] = pred == -1
    return result

def header():
    st.markdown("""
    <div class="hero">
      <h1>Transaction Risk Insights</h1>
      <p>Predictive Tax Compliance Risk &amp; Revenue Assurance Analytics Platform · BAN6800</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="notice"><b>Important:</b> This is an independent academic prototype using UK retail transactions from UCI Online Retail II. An anomaly flag is a signal for human review—not evidence of fraud, tax evasion, VAT liability or legal non-compliance. It is not a KRA system.</div>', unsafe_allow_html=True)

header()
with st.sidebar:
    st.title("Explore the prototype")
    page = st.radio("Dashboard sections", [
        "Overview", "Anomaly explorer", "Explainability", "Ethical compliance", "Monitoring"
    ])
    st.divider()
    st.caption("BAN6800 · MSc Data Analytics")
    st.caption("Model: Isolation Forest")
    st.caption("Source: UCI Online Retail II")

try:
    artifact = load_artifact()
    st.sidebar.success(f"Model loaded · {len(artifact['feature_names'])} features")
except Exception as exc:
    st.error(f"Unable to load the trained model: {exc}")
    st.stop()

if page == "Overview":
    st.subheader("Overview")
    st.write("A concise view of the model validation evidence and its appropriate interpretation.")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Source transactions", "1,067,371")
    c2.metric("Validation observations", "157,927")
    c3.metric("Isolation Forest flags", "4,880")
    c4.metric("Flag rate", "3.09%")
    st.markdown("#### Validation model comparison")
    comp = pd.DataFrame({
        "Method": ["MAD baseline", "Isolation Forest", "LOF (35 neighbours)"],
        "Flagged observations": [4901, 4880, 12273],
        "Flag rate (%)": [3.10, 3.09, 7.77],
    })
    fig = px.bar(comp, x="Method", y="Flag rate (%)", color="Method",
                 text="Flag rate (%)", color_discrete_sequence=[TEAL,CYAN,GOLD])
    fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                      yaxis_title="Share of validation observations (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(comp, hide_index=True, use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown("#### Additional review candidates")
        st.metric("Outside five existing rule flags", "1,290", "26.43% of Isolation Forest flags")
        st.write("These are additional unusual-pattern candidates, not confirmed errors or non-compliance.")
    with right:
        st.markdown("#### Temporal pattern")
        st.metric("Complete-month validation range", "2.99%–3.28%", "April–July 2011")
        st.write("No sustained increase was evident in these complete months. The observation window is short.")
    st.caption("Source: BAN6800 Module 4 Model Development and Validation Report. Methods were compared on the same internal chronological validation sample.")

elif page == "Anomaly explorer":
    st.subheader("Anomaly explorer")
    st.write("Score a single transaction or upload a CSV using the Module 4 API input schema.")
    with st.expander("Required CSV columns and example", expanded=False):
        schema = pd.DataFrame([{
            "Quantity": 2, "Price": 5.50, "InvoiceLineCount": 3,
            "InvoiceTotalQuantity": 8, "InvoiceTotalValue": 44.00,
            "InvoiceDate": "2011-04-05 10:30:00"
        }])
        st.dataframe(schema, hide_index=True, use_container_width=True)
        st.download_button("Download example CSV", schema.to_csv(index=False).encode("utf-8"),
                           "transaction_input_example.csv", "text/csv")
        st.caption("Invoice-level totals should describe the completed invoice. The model's intended scoring point is after invoice completion.")
    mode = st.radio("Input method", ["Enter one transaction", "Upload CSV"], horizontal=True)
    if mode == "Enter one transaction":
        with st.form("single_transaction"):
            a,b,c=st.columns(3)
            quantity=a.number_input("Quantity", value=2.0, step=1.0)
            price=b.number_input("Unit price", value=5.50, min_value=-100000.0, step=.5)
            line_count=c.number_input("Invoice line count", min_value=1, value=3, step=1)
            d,e,f=st.columns(3)
            total_qty=d.number_input("Invoice total quantity", value=8.0, step=1.0)
            total_value=e.number_input("Invoice total value", value=44.0, step=1.0)
            date=f.date_input("Invoice date", value=datetime(2011,4,5).date())
            time=st.time_input("Invoice time", value=datetime.strptime("10:30","%H:%M").time())
            submitted=st.form_submit_button("Score transaction", type="primary")
        if submitted:
            row=pd.DataFrame([{
                "Quantity":quantity,"Price":price,"InvoiceLineCount":int(line_count),
                "InvoiceTotalQuantity":total_qty,"InvoiceTotalValue":total_value,
                "InvoiceDate":f"{date} {time}"
            }])
            try:
                scored=score_rows(row,artifact)
                flag=bool(scored.iloc[0]["ReviewFlag"])
                if flag:
                    st.warning("Unusual pattern flagged — human review suggested.")
                else:
                    st.success("No anomaly detected by this model for the submitted input.")
                st.metric("Decision score", f"{scored.iloc[0]['DecisionScore']:.5f}")
                st.metric("Anomaly score", f"{scored.iloc[0]['AnomalyScore']:.5f}")
                st.dataframe(scored[["ModelFlag","AnomalyScore","DecisionScore"]],hide_index=True,use_container_width=True)
                st.info("This output is not a tax or legal conclusion. Verify the source invoice, cancellation/return context, data quality and supporting evidence.")
            except Exception as exc:
                st.error(str(exc))
    else:
        uploaded=st.file_uploader("Upload transaction CSV", type=["csv"])
        if uploaded is not None:
            try:
                data=pd.read_csv(uploaded)
                scored=score_rows(data,artifact)
                flagged=scored["ReviewFlag"].sum()
                c1,c2=st.columns(2)
                c1.metric("Rows scored",f"{len(scored):,}")
                c2.metric("Rows flagged",f"{flagged:,}",f"{flagged/len(scored)*100:.2f}% of uploaded rows" if len(scored) else "No rows")
                st.dataframe(scored,use_container_width=True)
                st.download_button("Download scored results",scored.to_csv(index=False).encode("utf-8"),
                                   "scored_transactions.csv","text/csv")
                st.warning("Uploaded data are processed in this app session for demonstration. Do not upload confidential taxpayer data, personal data or restricted records.")
            except Exception as exc:
                st.error(f"Could not score the uploaded file: {exc}")

elif page == "Explainability":
    st.subheader("What drives the model's outputs?")
    st.write("The Module 4 SHAP analysis examined a reproducible sample of 500 validation observations.")
    shap = pd.DataFrame({
        "Feature": ["Hour_cos","InvoiceTotalValue","InvoiceTotalQuantity","Line_Value","Price"],
        "Business interpretation": ["Transaction time pattern","Total invoice value","Total invoice quantity","Value of transaction line","Unit price"],
        "Finding": ["Among the strongest global contributors"]*5
    })
    st.dataframe(shap,hide_index=True,use_container_width=True)
    fig=px.bar(shap.sort_values("Feature",ascending=True),x="Feature",y=[1]*5,
               orientation="h",color="Feature",color_discrete_sequence=[TEAL,CYAN,GOLD,"#527B9A","#9B83B8"])
    fig.update_layout(showlegend=False,xaxis_visible=False,yaxis_title="",plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Local example from Module 4")
    st.write("Invoice C555935 was a cancellation transaction containing negative quantities. Its strongest reported local SHAP contributions were:")
    local=pd.DataFrame({
        "Feature":["InvoiceTotalQuantity","InvoiceTotalValue","Hour_cos","Line_Value","Quantity"],
        "SHAP contribution":[-1.28,-1.19,-1.10,-0.88,-0.48]
    })
    st.dataframe(local,hide_index=True,use_container_width=True)
    st.info("Plain language: cancellation-related quantity and invoice totals differed from patterns learned by the model. This may be legitimate business activity. SHAP explains model output contributions; it does not establish causation or fraud probability.")
    st.caption("The dashboard reports the documented SHAP findings. It does not calculate new per-upload SHAP explanations.")

elif page == "Ethical compliance":
    st.subheader("Ethical compliance and fairness")
    st.write("The fairness assessment is descriptive and restricted to the country groups available in the UK retail dataset.")
    fair=pd.DataFrame({
        "Country":["United Kingdom","EIRE","Germany","France"],
        "Validation invoices":[7867,111,176,130],
        "Anomalous invoices":[2165,32,46,23],
        "Anomaly rate (%)":[27.52,28.83,26.14,17.69],
        "Descriptive ratio vs UK":[1.000,1.048,.950,.643]
    })
    fig=px.bar(fair,x="Country",y="Anomaly rate (%)",text="Anomaly rate (%)",
               color="Country",color_discrete_sequence=[TEAL,CYAN,GOLD,"#527B9A"])
    fig.update_layout(showlegend=False,plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(fair,hide_index=True,use_container_width=True)
    st.markdown("#### What these results mean")
    st.markdown("""
    - The dataset contains no protected demographic attributes such as age, gender or race.
    - It also contains no verified compliance outcomes. Formal equalized-odds evaluation is therefore not possible.
    - Country is an observable grouping, not a protected demographic attribute in this analysis.
    - Country groups are very unequal in size; the ratios are screening indicators, not proof of discrimination or a legal determination.
    - No bias-mitigation adjustment was applied because the available data do not support a defensible protected-group intervention.
    """)
    st.markdown("#### Human oversight and transparency")
    st.success("An anomaly score is a signal for review, not proof of wrongdoing. No automated assessment, penalty, audit selection or adverse action should be based on a model output alone.")
    st.markdown("#### Known limitations")
    st.markdown("""
    - UK retail data are not representative of Kenyan tax returns, eTIMS or taxpayer compliance.
    - No verified anomaly labels: conventional accuracy, precision, recall, F1 and ROC-AUC cannot be calculated meaningfully.
    - False positives can include cancellations, returns, unusual bulk orders and data-quality issues.
    - The later-period test data had already been explored; results are based on internal chronological validation.
    """)
    st.caption("Source: BAN6800 Module 4 Model Development and Validation Report; Module 1 Ethical AI Charter.")

elif page == "Monitoring":
    st.subheader("Batch monitoring and governance")
    st.write(
        "This prototype checks the quality and scoring behaviour of a demonstration batch. "
        "It compares the observed flag rate with the documented 3.09% internal validation benchmark."
    )
    st.warning(
        "This is a screening aid, not a live production monitor or statistical drift detector. "
        "Do not upload confidential taxpayer, personal or restricted organisational data."
    )
    monitor_file = st.file_uploader(
        "Upload a non-confidential demonstration CSV for batch monitoring",
        type=["csv"],
        key="monitoring_csv"
    )
    if monitor_file is not None:
        try:
            monitor_input = pd.read_csv(monitor_file)
            monitor_scored = score_rows(monitor_input, artifact)
            monitor_result = monitor_batch(monitor_input, monitor_scored)
            m = monitor_result.to_dict()
            a, b, c, d = st.columns(4)
            a.metric("Rows received", f"{m['rows_received']:,}")
            b.metric("Rows flagged", f"{m['flagged_rows']:,}")
            c.metric("Observed flag rate", f"{m['observed_flag_rate']:.2%}")
            d.metric("Validation benchmark", f"{m['validation_benchmark_flag_rate']:.2%}")
            st.metric("Absolute difference from benchmark", f"{m['absolute_flag_rate_difference']:.2%}")
            if m["status"] == "REVIEW":
                st.error("Flag-rate difference exceeds the 2 percentage-point screening band. Investigate context; this is not proof of drift.")
            elif m["status"] == "WITHIN SCREENING BAND":
                st.success("Observed rate is within the illustrative screening band. This does not establish model stability.")
            else:
                st.info("No rows were supplied.")
            quality = pd.DataFrame([
                ["Missing required cells", m["missing_required_cells"]],
                ["Invalid date rows", m["invalid_date_rows"]],
                ["Invalid numeric cells", m["invalid_numeric_rows"]],
                ["Zero/negative price rows", m["zero_or_negative_price_rows"]],
                ["Negative quantity rows", m["negative_quantity_rows"]],
            ], columns=["Input quality check", "Count"])
            st.markdown("#### Input quality")
            st.dataframe(quality, hide_index=True, use_container_width=True)
            st.markdown("#### Monitoring limitations")
            for limitation in m["limitations"]:
                st.write(f"• {limitation}")
            st.download_button(
                "Download batch monitoring summary",
                pd.DataFrame([m]).to_csv(index=False).encode("utf-8"),
                "batch_monitoring_summary.csv",
                "text/csv"
            )
        except Exception as exc:
            st.error(f"Batch monitoring could not be completed: {exc}")
    else:
        st.info("Upload a small synthetic or otherwise non-confidential CSV using the six required scoring columns to generate a batch monitoring summary.")
