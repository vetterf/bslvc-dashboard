"""Validation helpers for shared grammar plot settings."""

import base64
import binascii
import json
import math
import re


MAX_ENCODED_SETTINGS_LENGTH = 100_000
MAX_DECODED_SETTINGS_LENGTH = 75_000
MAX_SELECTION_COUNT = 10_000

_TOP_LEVEL_KEYS = {
    "plot_type",
    "participants",
    "items",
    "pairs",
    "use_imputed",
    "item_plot_settings",
    "umap_settings",
    "participant_settings",
    "group_colors",
    "timestamp",
}
_ITEM_PLOT_MODES = {
    "normal",
    "split_by_variety",
    "twin_means",
    "diverging",
    "informant_boxplot",
    "correlation_matrix",
    "missing_values_heatmap",
}
_GROUP_BY_VALUES = {"variety", "vtype", "gender"}
_SORT_BY_VALUES = {"mean", "sd", "iqr", "kw", "alpha", "twin_difference"}
_STANDARDIZE_VALUES = {
    "none",
    "mean_center",
    "mean_center_col",
    "residuals",
    "zscore",
    "zscore_col",
    "l2",
    "mean_l2",
}
_COLOR_KINDS = {"variety", "gender", "vtype"}
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed.")
        result[key] = value
    return result


def _reject_non_finite_constant(value):
    raise ValueError(f"Invalid JSON number: {value}.")


def decode_settings_code(encoded):
    """Decode a bounded base64 JSON settings object and discard unknown keys."""
    if not isinstance(encoded, str) or not encoded or len(encoded) > MAX_ENCODED_SETTINGS_LENGTH:
        raise ValueError("Settings code is empty or too large.")

    try:
        decoded = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Invalid base64 settings code.") from error

    if len(decoded) > MAX_DECODED_SETTINGS_LENGTH:
        raise ValueError("Decoded settings are too large.")

    try:
        text = decoded.decode("utf-8")
        settings = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as error:
        raise ValueError("Invalid JSON settings object.") from error

    if not isinstance(settings, dict):
        raise ValueError("Settings must be a JSON object.")

    return {key: value for key, value in settings.items() if key in _TOP_LEVEL_KEYS}


def _selection(values, allowed_values):
    if not isinstance(values, list):
        return []

    result = []
    for value in values[:MAX_SELECTION_COUNT]:
        if type(value) not in (str, int):
            continue
        if value in allowed_values and value not in result:
            result.append(value)
    return result


def _finite_number(value, minimum, maximum, default):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    if not minimum <= value <= maximum or not math.isfinite(value):
        return default
    return value


def _choice(value, choices, default):
    return value if isinstance(value, str) and value in choices else default


def _range_slider(value):
    if not isinstance(value, list) or len(value) != 2:
        return None
    if any(
        isinstance(point, bool)
        or not isinstance(point, (int, float))
        or not 0 <= point <= 5
        or not math.isfinite(point)
        or point * 4 != round(point * 4)
        for point in value
    ):
        return None
    if value[1] - value[0] < 1:
        return None
    return value


def _sanitize_group_colors(group_colors, allowed_groups):
    if not isinstance(group_colors, dict):
        return None

    result = {}
    for kind in _COLOR_KINDS:
        groups = group_colors.get(kind)
        if not isinstance(groups, dict):
            continue
        valid_groups = allowed_groups.get(kind, set())
        colors = {
            group: color
            for group, color in groups.items()
            if isinstance(group, str)
            and group in valid_groups
            and isinstance(color, str)
            and _HEX_COLOR.fullmatch(color)
        }
        if colors:
            result[kind] = colors
    return result


def validate_settings(settings, allowed_participants, allowed_items, allowed_groups):
    """Normalize known settings against the controls and choices currently supported."""
    required_keys = {
        "plot_type",
        "participants",
        "items",
        "pairs",
        "use_imputed",
        "item_plot_settings",
        "umap_settings",
    }
    if not required_keys.issubset(settings):
        raise ValueError("Settings are missing required fields.")

    if not isinstance(settings["item_plot_settings"], dict) or not isinstance(settings["umap_settings"], dict):
        raise ValueError("Invalid settings structure.")

    pairs = settings["pairs"] if isinstance(settings["pairs"], bool) else False
    item_settings = settings["item_plot_settings"]
    umap_settings = settings["umap_settings"]
    participant_settings = settings.get("participant_settings")
    if not isinstance(participant_settings, dict):
        participant_settings = {}

    standardize = umap_settings.get("standardize", "none")
    if standardize is True:
        standardize = "zscore"
    elif not isinstance(standardize, str) or standardize not in _STANDARDIZE_VALUES:
        standardize = "none"

    normalized = {
        "plot_type": _choice(settings["plot_type"], {"item", "umap"}, "item"),
        "participants": _selection(settings["participants"], allowed_participants),
        "items": _selection(settings["items"], allowed_items[pairs]),
        "pairs": pairs,
        "use_imputed": settings["use_imputed"] if isinstance(settings["use_imputed"], bool) else False,
        "item_plot_settings": {
            "group_by": _choice(item_settings.get("group_by"), _GROUP_BY_VALUES, "variety"),
            "sort_by": _choice(item_settings.get("sort_by"), _SORT_BY_VALUES, "mean"),
            "plot_mode": _choice(item_settings.get("plot_mode"), _ITEM_PLOT_MODES, "normal"),
        },
        "umap_settings": {
            "n_neighbors": _finite_number(umap_settings.get("n_neighbors"), 2, 100, 25),
            "min_dist": _finite_number(umap_settings.get("min_dist"), 0, 0.99, 0.1),
            "distance_metric": _choice(
                umap_settings.get("distance_metric"),
                {"cosine", "euclidean", "manhattan"},
                "cosine",
            ),
            "standardize": standardize,
        },
        "participant_settings": {},
        "group_colors": _sanitize_group_colors(settings.get("group_colors"), allowed_groups),
    }

    if pairs and normalized["item_plot_settings"]["plot_mode"] == "twin_means":
        normalized["item_plot_settings"]["plot_mode"] = "normal"
    if (normalized["item_plot_settings"]["plot_mode"] != "twin_means"
            and normalized["item_plot_settings"]["sort_by"] == "twin_difference"):
        normalized["item_plot_settings"]["sort_by"] = "mean"

    for key in ("use_perceptual_scale",):
        value = item_settings.get(key)
        if isinstance(value, bool) and not pairs:
            normalized["item_plot_settings"][key] = value

    average_range = umap_settings.get("group_comparison_average_range")
    if average_range is not None:
        validated_range = _range_slider(average_range)
        if validated_range is not None:
            normalized["umap_settings"]["group_comparison_average_range"] = validated_range

    optional_umap_values = {
        "color_by": {"Variety", "Variety type", "Gender"},
        "size_by_purity": None,
        "densmap": None,
        "dens_lambda": (0.1, 10),
        "three_d": None,
        "four_d": None,
        "kde_contours": None,
    }
    for key, choices in optional_umap_values.items():
        value = umap_settings.get(key)
        if choices is not None and isinstance(value, str) and value in choices:
            normalized["umap_settings"][key] = value
        elif choices is None and key != "dens_lambda" and isinstance(value, bool):
            normalized["umap_settings"][key] = value
        elif key == "dens_lambda" and value is not None:
            normalized["umap_settings"][key] = _finite_number(value, *choices, 2.0)

    for key in ("regional_mapping", "include_ai"):
        value = participant_settings.get(key)
        if isinstance(value, bool):
            normalized["participant_settings"][key] = value

    if normalized["group_colors"] is None:
        del normalized["group_colors"]

    return normalized
