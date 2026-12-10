"""Shared charts and tables for model outputs."""

import altair as alt
import pandas as pd
import streamlit as st

OUTPUT_HIGH = "#ff4b4b"
OUTPUT_LOW = "#4bffff"


def output_scale(*, domain=None, difference=False):
    """Map low outputs to cyan, high outputs to red, and zero differences to white."""
    colors = [OUTPUT_LOW, "#ffffff", OUTPUT_HIGH] if difference else [OUTPUT_LOW, OUTPUT_HIGH]
    return alt.Scale(
        type="linear", range=colors, zero=False, nice=False,
        domain=domain if domain is not None else alt.Undefined,
        domainMid=0 if difference else alt.Undefined,
    )


def show_probability_table(result):
    probabilities = pd.DataFrame({
        "Class": [label.capitalize() for label in result["class_labels"]],
        "Probability": [f"{float(value):.1%}" for value in result["probabilities"]],
    })
    st.dataframe(probabilities.style.set_properties(subset=["Probability"], color=OUTPUT_HIGH), hide_index=True)


def draw_heatmap(
    matrix, row_labels, column_labels, x_title, y_title, *,
    show_column_label=True, domain=None, value_title="Value", difference=False,
):
    """Render the matrix with ordered axis labels and optional fixed colors."""
    cells = []
    for row_index, row_label in enumerate(row_labels):
        for column_index, column_label in enumerate(column_labels):
            cells.append({
                "row": row_label,
                "column": column_label,
                "value": float(matrix[row_index][column_index]),
            })

    x_axis = alt.X(
        "column:O", title=x_title, sort=list(column_labels),
        axis=alt.Axis(labels=show_column_label),
    )
    y_axis = alt.Y("row:O", title=y_title, sort=list(row_labels))
    if difference and domain is None:
        extent = max((abs(cell["value"]) for cell in cells), default=0) or 1
        domain = [-extent, extent]
    scale = output_scale(domain=domain, difference=difference)
    tooltip = [
        alt.Tooltip("row:O", title=y_title),
        alt.Tooltip("column:O", title=x_title),
        alt.Tooltip("value:Q", title=value_title, format=".3f"),
    ]
    chart = alt.Chart(pd.DataFrame(cells)).mark_rect().encode(
        x=x_axis, y=y_axis, color=alt.Color("value:Q", title=value_title, scale=scale), tooltip=tooltip,
    ).properties(height=min(670, max(200, 22 * len(row_labels))))
    st.altair_chart(chart)
