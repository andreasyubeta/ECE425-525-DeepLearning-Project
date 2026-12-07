"""Shared heatmap rendering for attention and activation data."""

import altair as alt
import pandas as pd
import streamlit as st


def draw_heatmap(matrix, row_labels, column_labels, x_title, y_title, show_column_label=True, domain=None):
    """Draws a heatmap with the given matrix, row labels, and column labels."""

    squares = []
    for row_index, row_label in enumerate(row_labels):
        for col_index, col_label in enumerate(column_labels):
            squares.append({
                "row" : row_label,
                "column" : col_label,
                "value" : float(matrix[row_index][col_index])   
            })

    table = pd.DataFrame(squares)

    x_axis = alt.X("column:O", title = x_title, sort=list(column_labels), axis=alt.Axis(labels=show_column_label))
    y_axis = alt.Y("row:O", title = y_title, sort=list(row_labels))
    color = alt.Color("value:Q", scale=alt.Scale(scheme="viridis", domain=domain if domain is not None else alt.Undefined))
    hover_text = ["row", "column", alt.Tooltip("value:Q", format=".3f")]

    chart = alt.Chart(table).mark_rect().encode(
        x=x_axis,
        y=y_axis,
        color=color,
        tooltip=hover_text
    )
    chart = chart.properties(height=min(670, max(200, 22 * len(row_labels))))
    st.altair_chart(chart)
