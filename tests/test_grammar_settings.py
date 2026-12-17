import base64
import json

import pytest

from pages.data.grammar_settings import decode_settings_code, validate_settings


def _encoded(value):
    return base64.b64encode(json.dumps(value).encode("utf-8")).decode("ascii")


def _settings(**overrides):
    settings = {
        "plot_type": "item",
        "participants": ["P1"],
        "items": ["A1"],
        "pairs": False,
        "use_imputed": True,
        "item_plot_settings": {
            "group_by": "vtype",
            "sort_by": "alpha",
            "plot_mode": "split_by_variety",
            "use_perceptual_scale": True,
            "not_a_control": "ignored",
        },
        "umap_settings": {
            "n_neighbors": 42,
            "min_dist": 0.3,
            "distance_metric": "manhattan",
            "standardize": "mean_center_col",
            "color_by": "Gender",
            "size_by_purity": True,
            "densmap": True,
            "dens_lambda": 3.5,
            "three_d": False,
            "four_d": True,
            "kde_contours": True,
            "group_comparison_average_range": [1, 4.5],
            "not_a_control": "ignored",
        },
        "participant_settings": {"regional_mapping": True, "include_ai": False},
        "group_colors": {"variety": {"US": "#abcdef"}},
    }
    settings.update(overrides)
    return settings


def _validate(settings):
    return validate_settings(
        settings,
        allowed_participants={"P1"},
        allowed_items={False: {"A1"}, True: {"A1-G1"}},
        allowed_groups={"variety": {"US"}, "gender": {"Female"}, "vtype": {"ENL"}},
    )


def test_decode_discards_unknown_fields_and_rejects_malformed_codes():
    decoded = decode_settings_code(_encoded({**_settings(), "future_option": "ignored"}))
    assert "future_option" not in decoded

    with pytest.raises(ValueError):
        decode_settings_code("not base64!")
    with pytest.raises(ValueError):
        decode_settings_code(_encoded(["not", "an", "object"]))


def test_decode_rejects_duplicate_json_keys_and_non_finite_numbers():
    duplicate_keys = base64.b64encode(b'{"plot_type":"item","plot_type":"umap"}').decode("ascii")
    non_finite = base64.b64encode(b'{"value":NaN}').decode("ascii")

    with pytest.raises(ValueError, match="Invalid JSON"):
        decode_settings_code(duplicate_keys)
    with pytest.raises(ValueError, match="Invalid JSON"):
        decode_settings_code(non_finite)


def test_validation_keeps_live_controls_and_discards_injected_or_unknown_values():
    settings = _settings(
        participants=["P1", "P1' OR 1=1 --"],
        items=["A1", "A1; DROP TABLE grammar"],
        unknown_setting={"nested": "ignored"},
        group_colors={
            "variety": {"US": "#abcdef", "unknown": "#123456", "bad-color": "url(javascript:1)"},
            "unknown_kind": {"US": "#000000"},
        },
    )

    validated = _validate(settings)

    assert validated["participants"] == ["P1"]
    assert validated["items"] == ["A1"]
    assert validated["item_plot_settings"] == {
        "group_by": "vtype",
        "sort_by": "alpha",
        "plot_mode": "split_by_variety",
        "use_perceptual_scale": True,
    }
    assert validated["umap_settings"] == {
        "n_neighbors": 42,
        "min_dist": 0.3,
        "distance_metric": "manhattan",
        "standardize": "mean_center_col",
        "color_by": "Gender",
        "size_by_purity": True,
        "densmap": True,
        "dens_lambda": 3.5,
        "three_d": False,
        "four_d": True,
        "kde_contours": True,
        "group_comparison_average_range": [1, 4.5],
    }
    assert validated["participant_settings"] == {
        "regional_mapping": True,
        "include_ai": False,
    }
    assert validated["group_colors"] == {"variety": {"US": "#abcdef"}}
    assert "unknown_setting" not in validated


def test_validation_falls_back_for_values_removed_from_the_interface():
    settings = _settings(
        plot_type=["umap"],
        item_plot_settings={
            "group_by": "age_group",
            "sort_by": "frequency",
            "plot_mode": "twin_correlation",
        },
        umap_settings={
            "n_neighbors": 1000,
            "min_dist": 1.5,
            "distance_metric": "not-a-metric",
            "standardize": "obsolete",
            "dens_lambda": float("inf"),
        },
    )

    validated = _validate(settings)

    assert validated["plot_type"] == "item"
    assert validated["item_plot_settings"] == {
        "group_by": "variety",
        "sort_by": "mean",
        "plot_mode": "normal",
    }
    assert validated["umap_settings"] == {
        "n_neighbors": 25,
        "min_dist": 0.1,
        "distance_metric": "cosine",
        "standardize": "none",
        "dens_lambda": 2.0,
    }


def test_validation_requires_core_sections():
    with pytest.raises(ValueError, match="missing required"):
        _validate({"plot_type": "umap"})
