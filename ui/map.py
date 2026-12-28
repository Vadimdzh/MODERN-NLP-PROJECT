"""Карта с подсказками. Контуры штатов входят в проект."""

import json
from functools import lru_cache

import altair as alt
import pandas as pd
import streamlit as st

from core.catalog import DATA


@lru_cache(maxsize=1)
def outlines():
    topo = json.loads((DATA / "raw/states-10m.json").read_bytes())
    states = topo["objects"]["states"]
    states["geometries"] = [s for s in states["geometries"] if int(s["id"]) <= 56]
    return topo


def draw_map(t, db, r, selected):
    try:
        topology = alt.InlineData(
            values=outlines(), format=alt.TopoDataFormat(type="topojson", feature="states")
        )
    except (OSError, ValueError, KeyError):
        st.caption(
            t("Контур карты недоступен. Результаты в таблице.", "Map unavailable. See the table.")
        )
        return
    ids = r.ids
    featured = selected or (ids[:5] if ids and r.rows[ids[0]].score is not None else [])
    eligible = set(ids)
    marks = []
    for k, c in db.items():
        row = r.rows[k]
        group = 2 if k in featured else int(k in eligible)
        marks.append(
            dict(
                x=c["lon"],
                y=c["lat"],
                label=c["label"],
                group=group,
                symbol=["cross", "circle", "diamond"][group],
                color=["#9caeac", "#158572", "#de652e"][group],
                size=[12, 21, 174][group],
                rent=(
                    t.money(row.rent)
                    if row.rent
                    else t.money(c["rent_1br"]) + " / " + t.money(c["rent_2br"])
                ),
                jan=t.value("jan_f", c["jan_f"]),
                jul=t.value("jul_f", c["jul_f"]),
                station=c["station_name"],
                status=" · ".join(t.reason(v) for v in row.violations) or t("Подходит", "Eligible"),
            )
        )
    base = alt.Chart(topology).mark_geoshape(fill="#dfeae4", stroke="#fafaf7", strokeWidth=1.5)
    pts = (
        alt.Chart(pd.DataFrame(marks).sort_values("group"))
        .mark_point(filled=True, stroke="#ffffff", strokeWidth=0.48, opacity=0.90)
        .encode(
            shape=alt.Shape("symbol:N", scale=None, legend=None),
            longitude="x:Q",
            latitude="y:Q",
            color=alt.Color("color:N", scale=None, legend=None),
            size=alt.Size("size:Q", scale=None, legend=None),
            tooltip=[
                alt.Tooltip(key + ":N", title=lbl)
                for key, lbl in [
                    ("label", t("Город", "City")),
                    ("status", t("Условия", "Criteria")),
                    ("rent", t("Аренда, ACS", "Rent, ACS")),
                    ("jan", t.label("jan_f")),
                    ("jul", t.label("jul_f")),
                    ("station", t("Станция", "Station")),
                ]
            ],
        )
    )
    chart = (
        (base + pts).project(type="albersUsa").properties(height=340).configure_view(stroke=None)
    )
    st.altair_chart(chart, width="stretch", theme=None)
    legend = [("#158572", t("Подходят", "Eligible")), ("#9caeac", t("Вне условий", "Excluded"))]
    if featured:
        legend.insert(
            0,
            ("#de652e", t("Выбрано", "Selected") if selected else t("Первая пятёрка", "Top five")),
        )
    st.html(
        '<div class="legend">'
        + "".join(
            f'<span><i style="background:{color}"></i>{label}</span>' for color, label in legend
        )
        + "</div>"
    )
