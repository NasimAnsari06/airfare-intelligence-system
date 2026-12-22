# Airfare Intelligence System
### Historical Fare Analytics · Route Insights · AI Assistant · Machine Learning

An interactive data science and AI-powered web application that transforms historical Indian domestic flight data into actionable airfare insights through exploratory analytics, airline comparisons, route intelligence, and a conversational Groq AI assistant inside a modern, translucent **Liquid Glass** UI.

**[Live Demo](https://airfare-intelligence-system-4hw9s5imhilyg8uxqzrm3z.streamlit.app/)**

---

## Overview

Airfare Intelligence System is designed to help users explore historical flight fares, understand pricing patterns across airlines and booking windows, investigate corridor-level spreads, and query dataset insights in plain English. It combines data analysis, interactive visualisations, a saved machine learning artifact, and Groq-powered conversational AI in a single Streamlit application.

## Key Capabilities

- **Fare Analytics** — Summarises flight records, carriers, active routes, average fares, AI Market Insights, median fare by airline, cabin class split, booking lead-time curve, and top 8 highest average-fare routes.
- **Fare Explorer** — Features a 6-column filter dock (Origin, Destination, Airline, Cabin, Departure Slot, Stops), days-left and fare range sliders, lowest recorded fare highlight, carrier/stop comparisons, sortable flight table (up to 500 rows), and CSV export.
- **Route Intelligence** — Explores corridor-level pricing dispersion, fare spreads, AI-generated insights, quartile box plots by carrier and cabin, and an aggregated corridor breakdown table.
- **Dataset Explorer** — Enables full-text search across historical records, filtered row/column/missing-cell counters, interactive preview (up to 1,000 rows), and CSV download.
- **AI Flight Assistant (Groq)** — Built-in English conversational assistant powered by Groq's active chat models (with automatic model fallback) and grounded in verified Pandas calculations to answer questions about routes, airlines, booking windows, and project architecture.

## Dataset at a Glance

| Metric | Value |
|---|---:|
| Flight records | 300,153 |
| Airlines | 6 |
| Cities | 6 |
| Unique routes | 30 |
| Average historical fare | ₹20,890 |
| Booking lead window | 1–49 days |

*Values represent the statistics displayed by the live application.*

## Technology Stack

**Language:** Python  
**Data Analysis:** Pandas, NumPy  
**Machine Learning:** Scikit-learn, Joblib (`best_model.joblib`)  
**AI Integration:** Groq API (dynamic active model selection with fallback)  
**Visualisation:** Plotly  
**Web Application & UI:** Streamlit with custom translucent Liquid Glass CSS  
**Development:** Jupyter Notebook, Git

## Project Structure

```text
airfare-intelligence-system/
├── Data/
│   └── airfare_data.csv
├── Model/
│   └── best_model.joblib
├── Notebook/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_preprocessing_modeling.ipynb
├── Airfare_Intelligence_System_Project_Report.pdf
├── README.md
├── app.py
└── requirements.txt
