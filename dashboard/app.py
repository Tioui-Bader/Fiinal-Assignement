from pathlib import Path
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html

DATA = Path("data/spacex_clean.csv")

df = pd.read_csv(DATA)

app = Dash(__name__)

fig_success = px.pie(
    df,
    names="landing_success",
    title="Landing Success Distribution"
)

fig_year = px.bar(
    df.groupby("year").size().reset_index(name="launches"),
    x="year",
    y="launches",
    title="SpaceX Launches by Year"
)

app.layout = html.Div([
    html.H1("SpaceX Launch Analytics Dashboard"),

    html.H2("Landing Success"),
    dcc.Graph(figure=fig_success),

    html.H2("Launches by Year"),
    dcc.Graph(figure=fig_year),
])

if __name__ == "__main__":
    app.run(debug=True)
