import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from datetime import datetime

st.set_page_config(page_title="Bunawan Tricycle Passenger Demand", page_icon="🛺", layout="wide")
AREAS = ["San Andres", "Consuelo", "Kalingayan", "San Teodoro", "Mambalili",
         "Poblacion", "Bunawan Brook", "Libertad", "Guitas", "San Marcos",
         "Nueva Era", "Hagnaya"]
REQUIRED = ["Date of Observation", "Selected Area", "Time Period",
            "Passenger Count", "Number of Tricycle Trips"]

st.title("Tricycle Passenger Demand Analysis")
st.caption("Selected Areas of Bunawan, Agusan del Sur | K-Means Clustering")

@st.cache_data
def load_sample():
    return pd.read_csv("data/sample_observations.csv")

with st.sidebar:
    st.header("Dashboard Controls")
    uploaded = st.file_uploader("Upload actual observation CSV", type=["csv"])
    st.caption("CSV must contain date, area, time period, passenger count and tricycle trips.")
    k = st.slider("Number of K-Means clusters", 2, 6, 3)

if uploaded:
    raw = pd.read_csv(uploaded)
    source_label = "Uploaded dataset"
else:
    raw = load_sample()
    source_label = "Illustrative sample dataset"

st.info(f"**Data source:** {source_label}. Sample records are for demonstration only, not actual field findings.")

# DATA EXPLORATION / DATA QUALITY
st.header("1. Data Exploration")
st.write("Dataset overview, summary statistics, trends, distributions, and missing-value analysis.")
st.subheader("Dataset overview")
a, b, c = st.columns(3)
a.metric("Rows", f"{len(raw):,}")
b.metric("Columns", f"{len(raw.columns):,}")
c.metric("Duplicate rows", f"{raw.duplicated().sum():,}")

missing_columns = [col for col in REQUIRED if col not in raw.columns]
if missing_columns:
    st.error("The CSV is missing required columns: " + ", ".join(missing_columns))
    st.stop()

missing_report = raw.isna().sum().rename("Missing Values").to_frame()
missing_report["Missing %"] = (missing_report["Missing Values"] / max(len(raw), 1) * 100).round(2)
st.subheader("Missing-value analysis")
st.dataframe(missing_report, use_container_width=True)
st.subheader("Summary statistics")
numeric_raw = raw[["Passenger Count", "Number of Tricycle Trips"]].apply(pd.to_numeric, errors="coerce")
st.dataframe(numeric_raw.describe().round(2), use_container_width=True)

df = raw.copy()
df["Date of Observation"] = pd.to_datetime(df["Date of Observation"], errors="coerce")
df["Passenger Count"] = pd.to_numeric(df["Passenger Count"], errors="coerce")
df["Number of Tricycle Trips"] = pd.to_numeric(df["Number of Tricycle Trips"], errors="coerce")
before_clean = len(df)
df = df.dropna(subset=REQUIRED)
df = df[(df["Passenger Count"] >= 0) & (df["Number of Tricycle Trips"] >= 0)]
df = df.drop_duplicates()
st.caption(f"Data preparation: {before_clean - len(df)} rows removed because of missing/invalid required values or duplicate rows. {len(df)} valid rows remain.")
if df.empty:
    st.warning("No valid records remain after cleaning.")
    st.stop()

with st.sidebar:
    st.divider()
    st.subheader("Filters")
    available_areas = sorted(df["Selected Area"].astype(str).unique())
    selected_areas = st.multiselect("Area", available_areas, default=available_areas)
    available_periods = sorted(df["Time Period"].astype(str).unique())
    selected_periods = st.multiselect("Time period", available_periods, default=available_periods)
    min_date, max_date = df["Date of Observation"].min().date(), df["Date of Observation"].max().date()
    date_range = st.date_input("Observation date range", value=(min_date, max_date),
                               min_value=min_date, max_value=max_date)

filtered = df[df["Selected Area"].astype(str).isin(selected_areas) &
              df["Time Period"].astype(str).isin(selected_periods)].copy()
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    filtered = filtered[(filtered["Date of Observation"].dt.date >= date_range[0]) &
                        (filtered["Date of Observation"].dt.date <= date_range[1])]
if filtered.empty:
    st.warning("No records match the selected filters. Change the filters to continue.")
    st.stop()

# INTERACTIVE VISUALIZATION
st.header("2. Interactive Visualization")
st.write("Use the filters to compare areas and time periods. Select an area below for a more detailed view.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Observation Records", f"{len(filtered):,}")
m2.metric("Total Passengers", f"{int(filtered['Passenger Count'].sum()):,}")
m3.metric("Total Tricycle Trips", f"{int(filtered['Number of Tricycle Trips'].sum()):,}")
m4.metric("Average Passengers / Record", f"{filtered['Passenger Count'].mean():.1f}")

area_summary = filtered.groupby("Selected Area", as_index=False).agg(
    Passengers=("Passenger Count", "sum"), Trips=("Number of Tricycle Trips", "sum"),
    Average_Passengers=("Passenger Count", "mean"))
period_summary = filtered.groupby("Time Period", as_index=False).agg(
    Passengers=("Passenger Count", "sum"), Trips=("Number of Tricycle Trips", "sum"))
date_summary = filtered.groupby("Date of Observation", as_index=False).agg(
    Passengers=("Passenger Count", "sum"), Trips=("Number of Tricycle Trips", "sum"))

tab1, tab2, tab3 = st.tabs(["Area comparison", "Time-period comparison", "Trend"])
with tab1:
    st.plotly_chart(px.bar(area_summary.sort_values("Passengers", ascending=False),
                           x="Selected Area", y="Passengers", color="Selected Area",
                           title="Total Passenger Count by Area"), use_container_width=True)
with tab2:
    st.plotly_chart(px.bar(period_summary, x="Time Period", y="Passengers", color="Time Period",
                           title="Passenger Demand by Time Period"), use_container_width=True)
with tab3:
    st.plotly_chart(px.line(date_summary, x="Date of Observation", y="Passengers", markers=True,
                            title="Passenger Demand Trend by Observation Date"), use_container_width=True)

st.subheader("Distribution of passenger counts")
st.plotly_chart(px.histogram(filtered, x="Passenger Count", nbins=15,
                             title="Passenger Count Distribution"), use_container_width=True)

st.subheader("Area drill-down")
drill_area = st.selectbox("Choose an area to inspect", sorted(filtered["Selected Area"].unique()))
area_detail = filtered[filtered["Selected Area"] == drill_area]
x1, x2 = st.columns(2)
x1.metric(f"{drill_area}: passengers", int(area_detail["Passenger Count"].sum()))
x2.metric(f"{drill_area}: trips", int(area_detail["Number of Tricycle Trips"].sum()))
st.dataframe(area_detail.sort_values("Date of Observation"), use_container_width=True, hide_index=True)

# DATA MINING
st.header("3. Data Mining Analysis")
st.write("K-Means groups observation records using passenger count and number of tricycle trips.")
features = filtered[["Passenger Count", "Number of Tricycle Trips"]].astype(float)
cluster_result = None
sil_score = None
if len(features) < 3 or features.nunique().min() < 2:
    st.warning("At least three valid records and variation in both numerical variables are needed for clustering.")
else:
    actual_k = min(k, len(features) - 1)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    model = KMeans(n_clusters=actual_k, random_state=42, n_init=10)
    labels = model.fit_predict(scaled)
    cluster_result = filtered.copy()
    cluster_result["Cluster"] = labels.astype(str)
    if len(np.unique(labels)) > 1 and len(features) > actual_k:
        sil_score = silhouette_score(scaled, labels)
    q1, q2 = st.columns(2)
    q1.plotly_chart(px.scatter(cluster_result, x="Passenger Count", y="Number of Tricycle Trips",
                               color="Cluster", hover_data=["Selected Area", "Time Period"],
                               title="K-Means Cluster Groups"), use_container_width=True)
    if sil_score is not None:
        q2.metric("Silhouette Score", f"{sil_score:.3f}")
    else:
        q2.info("Silhouette Score cannot be calculated for this filtered subset.")
    profile = cluster_result.groupby("Cluster", as_index=False).agg(
        Records=("Cluster", "size"), Avg_Passengers=("Passenger Count", "mean"),
        Avg_Trips=("Number of Tricycle Trips", "mean"))
    st.subheader("Cluster profiles")
    st.dataframe(profile.round(2), use_container_width=True, hide_index=True)

    st.subheader("Elbow Method")
    max_k = min(8, len(features) - 1)
    if max_k >= 2:
        inertias = []
        for candidate_k in range(2, max_k + 1):
            km = KMeans(n_clusters=candidate_k, random_state=42, n_init=10)
            km.fit(scaled)
            inertias.append({"K": candidate_k, "Inertia": km.inertia_})
        st.plotly_chart(px.line(pd.DataFrame(inertias), x="K", y="Inertia", markers=True,
                                title="Elbow Method: Compare K Values"), use_container_width=True)

# INTERPRETATION AND INSIGHTS
st.header("4. Interpretation and Insights")
high_area = area_summary.sort_values("Passengers", ascending=False).iloc[0]
low_area = area_summary.sort_values("Passengers", ascending=True).iloc[0]
busy_period = period_summary.sort_values("Passengers", ascending=False).iloc[0]
st.markdown(f"""
- **Highest observed passenger total:** {high_area['Selected Area']} ({int(high_area['Passengers'])} passengers).
- **Lowest observed passenger total:** {low_area['Selected Area']} ({int(low_area['Passengers'])} passengers).
- **Busiest observed time period:** {busy_period['Time Period']} ({int(busy_period['Passengers'])} passengers).
""")
st.caption("These are descriptions of the currently filtered records, not predictions of future passenger demand.")

# DECISION SUPPORT
st.header("5. Decision Support")
st.write("The indicators below translate observed patterns into possible actions for discussion. They are not automatic dispatch instructions.")
avg_area = area_summary["Passengers"].mean()
priority_areas = area_summary[area_summary["Passengers"] >= avg_area].sort_values("Passengers", ascending=False)
if not priority_areas.empty:
    st.subheader("Areas with above-average passenger totals")
    st.dataframe(priority_areas[["Selected Area", "Passengers", "Trips"]], use_container_width=True, hide_index=True)
    st.markdown("**Possible management action:** Tricycle operators and local stakeholders may review these areas and consider whether driver availability or waiting arrangements need attention during the observed periods.")
else:
    st.write("No area is above the average passenger total in the current filtered data.")
st.markdown("**Priority indicator:** Passenger totals above the average across the selected areas.")
st.markdown("**Suggested review:** Compare the area and time-period charts with additional observation days before making operational changes.")
st.warning("Use these findings as decision-support information only. Human review and local validation are required.")

# REPORTING
st.header("6. Reporting")
st.write("Download the filtered records and an analytical summary for decision-makers.")
st.download_button("Download filtered observation data (CSV)",
                   filtered.to_csv(index=False).encode("utf-8"),
                   "filtered_passenger_observations.csv", "text/csv")
report_lines = [
    "TRICYCLE PASSENGER DEMAND ANALYTICAL SUMMARY",
    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
    f"Data source: {source_label}",
    f"Records analyzed: {len(filtered)}",
    f"Total passengers: {int(filtered['Passenger Count'].sum())}",
    f"Total tricycle trips: {int(filtered['Number of Tricycle Trips'].sum())}",
    f"Average passengers per record: {filtered['Passenger Count'].mean():.2f}",
    f"Highest passenger total area: {high_area['Selected Area']} ({int(high_area['Passengers'])})",
    f"Lowest passenger total area: {low_area['Selected Area']} ({int(low_area['Passengers'])})",
    f"Busiest time period: {busy_period['Time Period']} ({int(busy_period['Passengers'])})",
    f"Silhouette score: {sil_score if sil_score is not None else 'Not available'}",
    "",
    "Decision-support note: Findings describe filtered observations and require human review.",
    "Sample data must not be represented as actual field findings."
]
st.download_button("Download analytical report (TXT)", "\n".join(report_lines),
                   "passenger_demand_analytical_report.txt", "text/plain")

st.header("Observation Data Table")
st.dataframe(filtered, use_container_width=True, hide_index=True)
st.caption("Research reminder: use authorized, actual observation data for final analysis. The sample CSV is only for testing the dashboard.")
