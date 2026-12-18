import numpy as np
import pandas as pd
import pytest
from io import StringIO
from types import SimpleNamespace
from scipy.stats import t

from pages.data.confidence_intervals import CI_METHODS, confidence_interval
from pages.data.lexicalFunctions import (
    aggregate_lexical_facets,
    compute_average_lexical_data,
    compute_dotplot_data,
)


def test_t_interval_uses_sample_degrees_of_freedom():
    values = np.array([1., 2., 4.])
    margin = t.ppf(.975, 2) * values.std(ddof=1) / np.sqrt(3)
    assert confidence_interval(values, "t") == pytest.approx((values.mean() - margin, values.mean() + margin))


def test_bootstrap_is_reproducible_and_order_independent():
    values = [0, 0, 1, 2, 4]
    lower, upper = confidence_interval(values, "bootstrap")
    assert (lower, upper) == confidence_interval(list(reversed(values)), "bootstrap")
    assert 0 <= lower < np.mean(values) < upper <= 4
    assert all(np.isnan(x) for x in confidence_interval([4, np.nan], "bootstrap"))


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_lexical_dotplot_and_facets_share_ci(method):
    rows = pd.DataFrame({
        "InformantID": ["a", "b", "c"],
        "Item": ["item"] * 3, "XGroup": ["All"] * 3,
        "Gender": ["Female"] * 3, "MainVariety": ["US"] * 3,
        "ValueType": ["numeric"] * 3, "NumericValue": [0., 1., 2.],
    })
    dot = compute_dotplot_data(rows, ci_method=method).iloc[0]
    facet = aggregate_lexical_facets(rows, series_by="variety", ci_method=method).iloc[0]
    assert (dot.CILower, dot.CIUpper) == pytest.approx((facet.CILower, facet.CIUpper))
    assert (dot.CILower, dot.CIUpper) == pytest.approx(confidence_interval([0, 1, 2], method))


def test_average_lexical_bootstrap_resamples_participants_not_items():
    rows = pd.DataFrame({
        "InformantID": ["a", "a", "b", "b"],
        "Item": ["one", "two", "one", "two"],
        "XGroup": ["20-29"] * 4, "MainVariety": ["US"] * 4,
        "ValueType": ["numeric"] * 4, "NumericValue": [0., 0., 2., 2.],
    })
    normal = compute_average_lexical_data(rows, series_by="variety").iloc[0]
    bootstrap = compute_average_lexical_data(rows, series_by="variety", ci_method="bootstrap").iloc[0]
    assert normal.CILower == normal.CIUpper == 1
    assert bootstrap.CILower == 0
    assert bootstrap.CIUpper == 2


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_grammar_item_plot_receives_selected_interval(monkeypatch, method):
    from pages.data import grammarFunctions as grammar

    raw = pd.DataFrame({
        "InformantID": ["a", "b", "c"], "MainVariety": ["US"] * 3,
        "A1": [0., 1., 2.],
    })
    metadata = pd.DataFrame({"question_code": ["A1"], "also_in_item": [None], "item": ["Sentence"]})
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarData", lambda **kwargs: raw.copy())
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarMeta", lambda **kwargs: metadata.copy())
    monkeypatch.setattr(grammar.retrieve_data, "getInformantDataGrammar", lambda **kwargs: raw[["InformantID", "MainVariety"]])
    monkeypatch.setattr(grammar.retrieve_data, "get_color_for_variety", lambda **kwargs: {})
    monkeypatch.setattr(grammar, "get_balanced_informants", lambda ids, group: ids)
    monkeypatch.setattr(grammar, "create_dodged_item_plot", lambda frame, *args, **kwargs: frame)

    result = grammar.getItemPlot(["a", "b", "c"], ["A1"], ci_method=method)
    lower, upper = confidence_interval([0., 1., 2.], method)
    assert result.iloc[0]["lower_ci"] == pytest.approx(1 - max(lower, 0))
    assert result.iloc[0]["upper_ci"] == pytest.approx(min(upper, 5) - 1)


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_grammar_item_export_uses_and_records_rendered_method(monkeypatch, method):
    import app
    from pages import grammar
    from pages.data import grammarFunctions as gf

    raw = pd.DataFrame({
        "InformantID": ["a", "b", "c"], "MainVariety": ["US"] * 3,
        "A1": [0., 1., 2.],
    })
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarData", lambda **kwargs: raw.copy())
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarMeta", lambda **kwargs: pd.DataFrame({"question_code": ["A1"]}))
    monkeypatch.setattr(grammar.retrieve_data, "getInformantDataGrammar", lambda **kwargs: raw[["InformantID", "MainVariety"]])
    monkeypatch.setattr(grammar.retrieve_data, "get_database_version", lambda: "test")
    monkeypatch.setattr(gf, "get_balanced_informants", lambda ids, group: ids)
    monkeypatch.setattr(gf, "create_zip_download", lambda name, csv, log: (csv, log))
    settings = {
        "participants": ["a", "b", "c"], "items": ["A1"], "groupby": "variety",
        "sortby": "mean", "plot_mode": "normal", "pairs": False, "use_imputed": False,
        "ci_method": method,
    }

    csv, log = grammar.download_item_plot_data(1, settings)
    row = pd.read_csv(StringIO(csv)).iloc[0]
    lower, upper = confidence_interval([0., 1., 2.], method)
    assert row.lower_ci == pytest.approx(max(lower, 0))
    assert row.upper_ci == pytest.approx(min(upper, 5))
    assert f"Confidence Interval Method: {CI_METHODS[method]}" in log


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_grammar_aggregated_export_uses_and_records_method(monkeypatch, method):
    import app
    from pages import grammar
    from pages.data import grammarFunctions as gf

    raw = pd.DataFrame({
        "InformantID": ["a", "b", "c"], "MainVariety": ["US"] * 3,
        "A1": [0., 1., 2.],
    })
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarData", lambda **kwargs: raw.copy())
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarMeta", lambda **kwargs: pd.DataFrame({"question_code": ["A1"]}))
    monkeypatch.setattr(grammar.retrieve_data, "getInformantDataGrammar", lambda **kwargs: raw[["InformantID", "MainVariety"]])
    monkeypatch.setattr(gf, "get_balanced_informants", lambda ids, group: ids)
    monkeypatch.setattr(gf, "create_participant_group_mapping", lambda data: "")
    monkeypatch.setattr(gf, "create_zip_download_multi", lambda name, files, log: (files, log))

    files, log = grammar.export_aggregated_item_data(
        1, ["a", "b", "c"], ["A1"], False, False, False, False,
        "variety", False, False, method,
    )
    row = pd.read_csv(StringIO(files["aggregated_data.csv"])).iloc[0]
    lower, upper = confidence_interval([0., 1., 2.], method)
    assert row.lower_ci == pytest.approx(max(lower, 0))
    assert row.upper_ci == pytest.approx(min(upper, 5))
    assert f"Confidence Interval Method: {CI_METHODS[method]}" in log


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_lexical_aggregate_export_uses_and_records_method(monkeypatch, method):
    import app
    from pages import lexical_sets as lexical

    informants = pd.DataFrame({
        "InformantID": ["a", "b", "c"], "Age": [25, 26, 27],
        "Gender": ["Female"] * 3, "MainVariety": ["US"] * 3, "Year": [2020] * 3,
    })
    raw = pd.DataFrame({"InformantID": ["a", "b", "c"], "A": [0., 1., 2.]})
    monkeypatch.setattr(lexical, "lexical_snapshot", lambda: SimpleNamespace(raw=raw, item_meta={}))
    monkeypatch.setattr(lexical, "_resolve_lexical_selection", lambda *args: (informants, ["a", "b", "c"], ["A"]))
    monkeypatch.setattr(lexical.retrieve_data, "get_database_version", lambda: "test")
    monkeypatch.setattr(lexical, "create_zip_download", lambda name, csv, log: (csv, log))

    csv, log = lexical.download_lexical_aggregated_data(
        1, [], [], "variety", "apparent_time", False, "alphabetical", method, None,
    )
    row = pd.read_csv(StringIO(csv)).iloc[0]
    lower, upper = confidence_interval([0., 1., 2.], method)
    assert (row.CILower, row.CIUpper) == pytest.approx((lower, upper))
    assert f"Confidence interval method: {CI_METHODS[method]}" in log


@pytest.mark.parametrize("method", ["t", "bootstrap"])
def test_group_comparison_uses_selected_method(monkeypatch, method):
    import app
    from pages import grammar

    ids = ["a", "b", "c", "d", "e", "f"]
    raw = pd.DataFrame({"InformantID": ids, "A1": [0., 1., 2., 2., 3., 4.]})
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarData", lambda **kwargs: raw.copy())
    monkeypatch.setattr(grammar.retrieve_data, "getGrammarMeta", lambda **kwargs: pd.DataFrame({
        "question_code": ["A1"], "item": ["Sentence"],
    }))
    monkeypatch.setattr(grammar, "ctx", SimpleNamespace(triggered_id="render-rf-plot"))
    monkeypatch.setattr(grammar, "get_cached_rf_plot", lambda data, *args, **kwargs: data)
    figure = {"data": [
        {"type": "scatter", "name": label, "ids": subset, "marker": {"color": [color] * len(subset)}}
        for label, subset, color in [("A", ids[:3], "blue"), ("B", ids[3:], "red")]
    ]}

    plotted, *_ = grammar.renderRFPlot(
        1, ["A1"], 0, [0, 5], figure, ids, {"pairs": False},
        False, False, False, ci_method=method,
    )
    row = plotted.loc[plotted["group"] == "A"].iloc[0]
    lower, upper = confidence_interval([0., 1., 2.], method)
    assert row.lower_ci == pytest.approx(1 - lower)
    assert row.upper_ci == pytest.approx(upper - 1)
