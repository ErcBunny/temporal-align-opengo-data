"""Fixed manual review evidence, independent of rendering or automatic attribution."""

MANUAL_TAKE_FLAGS = {name: ['known wrong correction (manual negative control; device attribution undetermined)']
                     for name in ('WPD015/FreeWalk', 'WPD017s2/SelfPace')}
