"""Helpers for consistently ordering dropdown options."""


def ordered_select_options(options, default_value, *, mark_default=True):
    """Put the default first and sort every remaining option alphabetically."""
    normalized = []
    for option in options:
        item = dict(option)
        label = str(item.get("label", "")).strip()
        if mark_default and label.lower().endswith("(default)") and item.get("value") != default_value:
            label = label[:-len("(default)")].strip()
        item["label"] = label
        normalized.append(item)

    default = [item for item in normalized if item.get("value") == default_value]
    others = [item for item in normalized if item.get("value") != default_value]
    others.sort(key=lambda item: str(item["label"]).casefold())

    if mark_default:
        for item in default:
            if not str(item["label"]).lower().endswith("(default)"):
                item["label"] = f"{item['label']} (default)"

    return default + others
