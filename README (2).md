# Tricycle Passenger Demand Dashboard

**Research title:** Data Mining Tricycle Passenger Demand Patterns Across Selected Areas of Bunawan, Agusan del Sur Using K-Means Clustering

This Streamlit application is organized according to the six required dashboard modules in the Capstone instructions:

1. **Data Exploration** — dataset overview, summary statistics, trends, distributions, and missing-value analysis.
2. **Data Mining Analysis** — K-Means clustering, cluster profiles, Silhouette Score, and Elbow Method.
3. **Interactive Visualization** — dynamic charts, area/date/time filters, comparisons, and area drill-down.
4. **Interpretation and Insights** — explanations of the highest/lowest observed passenger totals and busiest time period.
5. **Decision Support** — above-average passenger-demand indicators and possible management actions for human review.
6. **Reporting** — downloadable filtered CSV data and analytical TXT summary.

## Included areas
San Andres, Consuelo, Kalingayan, San Teodoro, Mambalili, Poblacion, Bunawan Brook, Libertad, Guitas, San Marcos, Nueva Era, Hagnaya.

## Important data note
`data/sample_observations.csv` contains illustrative sample data so the app can be tested immediately. It is **not actual passenger-count data from Bunawan** and must not be reported as collected research findings. Replace it with real observation records gathered with the required permissions.

## Required CSV columns
- `Date of Observation`
- `Selected Area`
- `Time Period`
- `Passenger Count`
- `Number of Tricycle Trips`

Optional display columns: `Observation ID`, `Observation Interval`.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Upload to GitHub
1. Extract this ZIP file.
2. Create a new GitHub repository, for example `tricycle-passenger-demand-dashboard`.
3. Upload `app.py`, `requirements.txt`, `README.md`, and the `data` folder.
4. Commit the files to the `main` branch.

## Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app**.
3. Select the repository and `main` branch.
4. Set the main file path to `app.py`.
5. Click **Deploy**.

When you update the files in GitHub, Streamlit Community Cloud can redeploy the app from that repository.
