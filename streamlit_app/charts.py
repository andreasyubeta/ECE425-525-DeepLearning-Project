"""Shared heatmap rendering for attention and activation data."""

import altair as alt
import pandas as pd
import streamlit as st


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
    scale = alt.Scale(
        scheme="redblue" if difference else "viridis",
        domainMid=0 if difference else alt.Undefined,
        domain=domain if domain is not None else alt.Undefined,
    )
    tooltip = [
        alt.Tooltip("row:O", title=y_title),
        alt.Tooltip("column:O", title=x_title),
        alt.Tooltip("value:Q", title=value_title, format=".3f"),
    ]
    chart = alt.Chart(pd.DataFrame(cells)).mark_rect().encode(
        x=x_axis, y=y_axis, color=alt.Color("value:Q", title=value_title, scale=scale), tooltip=tooltip,
    ).properties(height=min(670, max(200, 22 * len(row_labels))))
    st.altair_chart(chart)
