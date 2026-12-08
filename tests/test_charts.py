import matplotlib.figure
import pandas as pd
from charts import plot_resolution_by_category, plot_churn_by_contract_and_autopay


def test_plot_resolution_by_category():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = plot_resolution_by_category(tickets)
    assert isinstance(fig, matplotlib.figure.Figure)
    ax = fig.axes[0]
    assert ax.get_title() != ""
    assert ax.get_xlabel() != ""
    assert ax.get_ylabel() != ""
    assert len(ax.get_xticklabels()) == 6


def test_plot_churn_by_contract_and_autopay():
    subs = pd.read_csv("data/clean/subscribers.csv")
    fig = plot_churn_by_contract_and_autopay(subs)
    assert isinstance(fig, matplotlib.figure.Figure)
    ax = fig.axes[0]
    assert ax.get_title() != ""
    assert ax.get_xlabel() != ""
    assert ax.get_ylabel() != ""
    assert len(ax.patches) == 6