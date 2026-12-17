"""Channel validation for TongYun physical feature groups.

The group config is part of the experiment definition: silently dropping
variables would change the experiment without changing the config. This
helper therefore fails fast instead of filtering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def validate_group_var_map(
    group_var_map: Mapping[str, Iterable[str]],
    in_names: Iterable[str],
    *,
    source: str | None = None,
    data_path: str | None = None,
) -> None:
    """Validate that declared groups exactly match the dataset channels.

    Raises ``ValueError`` when a declared variable is absent, a group becomes
    empty, a group variable appears in multiple groups, or a dataset channel is
    not covered by any group. The message lists every problem at once so the
    config can be fixed in one pass.
    """
    available = list(in_names)
    available_set = set(available)
    location = f" {source}" if source else ""
    dataset = str(data_path) if data_path else "unknown dataset"

    duplicated_channels = sorted({name for name in available if available.count(name) > 1})

    owners: dict[str, list[str]] = {}
    for group_name, variables in group_var_map.items():
        for var in variables:
            owners.setdefault(var, []).append(group_name)
    duplicated_vars = {var: names for var, names in owners.items() if len(names) > 1}

    missing_by_group: dict[str, list[str]] = {}
    empty_groups: list[str] = []
    for group_name, variables in group_var_map.items():
        variables = list(variables)
        missing = [var for var in variables if var not in available_set]
        if missing:
            missing_by_group[group_name] = missing
        if not any(var in available_set for var in variables):
            empty_groups.append(group_name)

    assigned = {var for variables in group_var_map.values() for var in variables if var in available_set}
    unassigned = [name for name in available if name not in assigned]

    if not (duplicated_channels or duplicated_vars or missing_by_group or unassigned):
        return

    lines = [f"Feature group config validation failed{location}: dataset={dataset}, channels={len(available)}."]
    if duplicated_channels:
        lines.append(f"Duplicated dataset channels: {duplicated_channels}")
    if duplicated_vars:
        lines.append("Variables assigned to multiple groups:")
        lines.extend(f"  {var}: {names}" for var, names in duplicated_vars.items())
    if missing_by_group:
        lines.append("Declared variables missing from the dataset:")
        lines.extend(f"  {group_name}: {missing}" for group_name, missing in missing_by_group.items())
    if empty_groups:
        lines.append(f"Groups with no available channels: {empty_groups}")
    if unassigned:
        lines.append(f"Dataset channels not covered by any group ({len(unassigned)}): {unassigned}")
    lines.append("Fix group_var_map in the config to match the dataset channels, " "or use a config built for this dataset.")
    raise ValueError("\n".join(lines))
