# SpaceX Applied Data Science Capstone

This repository contains the complete workflow for the IBM Applied Data Science Capstone project:

**Data Collection → Web Scraping → Data Wrangling → EDA → SQL → Folium → Plotly Dash → Predictive Analysis**

## Project objective

The objective is to analyze SpaceX Falcon 9 launch data and build a machine-learning model that predicts whether the first stage will successfully land.

## Repository structure

```text
spacex-data-science-capstone/
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_web_scraping.ipynb
│   ├── 03_data_wrangling.ipynb
│   ├── 04_eda_visualization.ipynb
│   ├── 05_eda_sql.ipynb
│   └── 06_predictive_analysis.ipynb
├── src/
│   ├── data_collection.py
│   ├── web_scraping.py
│   ├── data_wrangling.py
│   ├── eda_visualization.py
│   ├── eda_sql.py
│   ├── folium_map.py
│   └── predictive_analysis.py
├── dashboard/
│   └── app.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the workflow

```bash
python src/data_collection.py
python src/web_scraping.py
python src/data_wrangling.py
python src/eda_visualization.py
python src/eda_sql.py
python src/folium_map.py
python src/predictive_analysis.py
```

To launch the Dash application:

```bash
python dashboard/app.py
```

## Main technologies

- Python
- Pandas
- NumPy
- Requests
- BeautifulSoup
- Matplotlib
- Seaborn
- Plotly
- Folium
- SQLite
- Scikit-learn
- Dash

## Important

Run the data-collection and analysis scripts before presenting numerical results. The values in the presentation should come from the generated dataset and model evaluation, not from invented figures.

## GitHub

After uploading this repository, replace the placeholder GitHub URL in the final presentation with your own repository URL.
