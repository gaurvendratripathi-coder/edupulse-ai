# EduPulse AI — Student Performance Prediction Platform

An end-to-end, cross-device AI/ML web application built with **Python**, **Streamlit**, **Scikit-learn**, **Plotly**, **SQLite**, and **ReportLab** to analyze student learning indicators, predict academic performance tiers, and generate downloadable PDF diagnostic reports.

- **Live Demo:** https://edupulse-ai-gt.streamlit.app/
- **Source Code:** https://github.com/gaurvendratripathi-coder/edupulse-ai
- **Author:** Gaurvendra Tripathi (GT Analytics)

## Key Features
- **Cross-Device Responsive UI:** Adaptive layout featuring a full desktop sidebar, mobile quick-navigation dropdown, 2-column mobile KPI grid, and touch-safe dark Plotly charts.
- **Executive Analytics Dashboard:** Real-time KPIs, attendance-colored marks snapshot bar chart, Top Performers rankings, and an interactive 3D Constellation view.
- **Random Forest Performance Predictor:** 220-tree classifier trained on 900 balanced synthetic samples across 6 weighted indicators (`attendance`, `previous_marks`, `study_hours`, `assignments`, `participation`, `sleep_hours`), predicting probabilities across *Needs Support*, *Average*, *Good*, and *Excellent*.
- **Cohort & Model Diagnostics:** Tier distribution donut chart, indicator correlation matrix, feature importance bar chart, and confusion matrix.
- **Automated PDF Diagnostic Reports:** One-click ReportLab report with indicator breakdowns, tier probability bars, and personalized study action plans.
- **SQLite CRUD & CSV Export:** Searchable, filterable, and sortable student record manager with CSV export and a one-click 8-student demo batch loader.

## Tech Stack
`Python 3` · `Streamlit` · `Scikit-learn` · `Plotly 3D` · `Pandas` · `NumPy` · `SQLite3` · `ReportLab`

## Run Locally
```bash
git clone [https://github.com/gaurvendratripathi-coder/edupulse-ai.git](https://github.com/gaurvendratripathi-coder/edupulse-ai.git)
cd edupulse-ai
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Trained on balanced synthetic data (900 samples) to demonstrate the full ML-to-deployment workflow; real institutional datasets can be swapped in directly.
- On Streamlit Community Cloud's free tier, local SQLite storage (`edupulse_gt.db`) is temporary and resets when the app sleeps or restarts—use **Load Demo Batch (8)** for instant exploration.
