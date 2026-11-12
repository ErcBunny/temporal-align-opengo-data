"""Explicit negative evidence is distinct from advisory quality flags."""


def positive_exclusion(take):
    """Reason an explicit known-wrong control cannot enter a positive corpus."""
    verdict = take.get('review_verdict') or {}
    status = verdict.get('status') if isinstance(verdict, dict) else verdict
    if status == 'known_wrong_correction':
        return 'explicit known-wrong correction (negative control)'
    # Accept the portable wording used in release metadata. Other advisory
    # flags retain the corpus's configured quality policy.
    for flag in (*take.get('flags', ()), *take.get('take_flags', ())):
        text = str(flag).lower()
        if 'known wrong correction' in text or 'manual negative control' in text:
            return 'explicit known-wrong correction (negative control)'
    return None
