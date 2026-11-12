"""Deterministic dependency selection, independent of requested output subsets."""


def group_closure(selected, groups):
    required = set(selected)
    while True:
        expanded = required | {name for group in groups if required.intersection(group) for name in group}
        if expanded == required:
            return sorted(required)
        required = expanded
