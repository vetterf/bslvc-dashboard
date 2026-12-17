from types import SimpleNamespace

import pandas as pd
import pytest
from dash import no_update

from pages.data.grammarFunctions import getMetaTable


@pytest.mark.parametrize("pairs", [False, True])
def test_grammar_table_uses_multi_row_click_selection(pairs):
    metadata = pd.DataFrame([{
        "question_code": "A1",
        "question_code_written": "G21",
        "group_finegrained": "Group",
        "feature_ewave": "eWAVE",
        "feature_ewave_id": "1",
        "item": "Item",
        "group_ewave": "Area",
        "feature": "Feature",
        "section": "Spoken",
    }])

    grid = getMetaTable(metadata, pairs=pairs).children[1]
    assert grid.dashGridOptions["rowSelection"] == {
        "mode": "multiRow",
        "checkboxes": False,
        "headerCheckbox": False,
        "enableClickSelection": True,
    }
    assert grid.rowData[0]["Item Code"] == ("A1 - G21" if pairs else "A1")


@pytest.mark.parametrize(
    ("pairs", "rows", "codes"),
    [
        (False, [{"Item Code": "A1"}, {"Item Code": "A2"}], ["A1", "A2"]),
        (True, [{"Item Code": "A1 - G21"}, {"Item Code": "A2 - G22"}], ["A1-G21", "A2-G22"]),
    ],
)
def test_transfer_selected_rows_to_and_from_tree(pairs, rows, codes):
    import app  # Registers Dash pages before importing the callback module.
    from pages.grammar import deselect_table_rows_in_tree, select_table_rows_in_tree

    selected = select_table_rows_in_tree(1, rows, ["existing", codes[0]], pairs)
    assert set(selected) == {"existing", *codes}
    assert deselect_table_rows_in_tree(1, rows, selected, pairs) == ["existing"]
    assert select_table_rows_in_tree(1, [], selected, pairs) is no_update
    assert deselect_table_rows_in_tree(1, [], selected, pairs) is no_update


@pytest.mark.parametrize("imputed", [False, True])
def test_group_comparison_ranks_items_by_kruskal_wallis(imputed, monkeypatch, tmp_path):
    import app
    from diskcache import Cache

    from pages import grammar

    separated, overlapping = "A1-G21", "A2-G22"
    ids = ["p1", "p2", "p3", "p4", "p5", "p6"]
    ratings = pd.DataFrame({
        "InformantID": ids,
        separated: [-3, -2, -1 if imputed else None, 1, 2, 3],
        overlapping: [1, 2, 3, 1, 2, 3],
    })

    def get_data(**kwargs):
        assert kwargs["imputed"] is imputed
        return ratings

    monkeypatch.setattr(grammar.retrieve_data, "getGrammarData", get_data)
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarMeta", lambda **_: pd.DataFrame({
        "item_pair": [separated, overlapping],
        "item": ["Separated", "Overlapping"],
    }))
    monkeypatch.setattr(grammar, "ctx", SimpleNamespace(triggered_id="render-rf-plot"))
    figure = {"data": [
        {"type": "scatter", "name": label, "ids": subset, "marker": {"color": [color] * len(subset)}}
        for label, subset, color in [("A", ids[:3], "blue"), ("B", ids[3:], "red")]
    ]}

    with Cache(tmp_path) as cache:
        monkeypatch.setattr(grammar, "plot_cache", cache)
        plot, _, _, _, _, _, _, table, _ = grammar.renderRFPlot(
            1, [overlapping, separated], 0, [-5, 5], figure, ids,
            {"pairs": True}, imputed, False, False,
        )

    trace = next(trace for trace in plot.data if trace.name == "Kruskal-Wallis ε²")
    assert list(trace.x) == [separated, overlapping]
    rows = table.children[1].rowData
    assert [row["Item Code"] for row in rows] == [separated, overlapping]
    assert rows[0]["A (n)"] == (3 if imputed else 2)
    assert rows[0]["Kruskal-Wallis ε²"] > rows[1]["Kruskal-Wallis ε²"] == 0
