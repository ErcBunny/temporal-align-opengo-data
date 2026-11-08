"""de Leva's (1996) segment parameters, for the whole-body centre of mass of the Newton check."""

# de Leva (1996, Table 4): segment -> (origin landmark, other landmark, female (mass fraction, CM position from
# the origin as a fraction of the length), male (the same)).
DE_LEVA = {
    'head': ('VERT', 'MIDG', (0.0668, 0.5894), (0.0694, 0.5976)),
    'upper trunk': ('SUPR', 'XYPH', (0.1545, 0.2077), (0.1596, 0.2999)),
    'middle trunk': ('XYPH', 'OMPH', (0.1465, 0.4512), (0.1633, 0.4502)),
    'lower trunk': ('OMPH', 'MIDH', (0.1247, 0.4920), (0.1117, 0.6115)),
    'upper arm': ('SJC', 'EJC', (0.0255, 0.5754), (0.0271, 0.5772)),
    'forearm': ('EJC', 'WJC', (0.0138, 0.4559), (0.0162, 0.4574)),
    'hand': ('WJC', 'MET3', (0.0056, 0.7474), (0.0061, 0.7900)),
    'thigh': ('HJC', 'KJC', (0.1478, 0.3612), (0.1416, 0.4095)),
    'shank': ('KJC', 'AJC', (0.0481, 0.4352), (0.0433, 0.4395)),
    'foot': ('HEEL', 'TTIP', (0.0129, 0.4014), (0.0137, 0.4415)),
}
DE_LEVA_BILATERAL = ('upper arm', 'forearm', 'hand', 'thigh', 'shank', 'foot')
# de Leva's mean trunk lengths (mm): SUPR-XYPH, XYPH-OMPH, OMPH-MIDH; they place XYPH and OMPH between SUPR
# and MIDH, as the SMPL mesh shows no xiphoid or navel.
DE_LEVA_TRUNK_MM = {'female': (142.5, 204.5, 181.5), 'male': (170.7, 215.5, 145.7)}
# de Leva's mean segment lengths (mm; Table 4), for segments a marker set does not cover: head (VERT-MIDG), upper arm
# (SJC-EJC), forearm (EJC-WJC), hand (WJC-MET3).
DE_LEVA_LENGTH_MM = {'female': dict(head=243.7, upper_arm=275.1, forearm=264.3, hand=78.0),
                     'male': dict(head=242.9, upper_arm=281.7, forearm=268.9, hand=86.2)}


def centre_of_mass(landmark, gender, *, sides=('L', 'R'), single_side=None):
    """Mass-weighted segment centres; dataset adapters define all landmarks.

    Side labels and iteration order remain explicit, including the label used
    for unpaired segments. No landmark or coordinate-system approximation is
    shared by this calculation.
    """
    index = {'female': 2, 'male': 3}[gender]
    total, weight = 0.0, 0.0
    for segment, row in DE_LEVA.items():
        mass, cm = row[index]
        for side in (sides if segment in DE_LEVA_BILATERAL else (single_side,)):
            origin, other = landmark(row[0], side), landmark(row[1], side)
            total = total + mass * (origin + cm * (other - origin))
            weight += mass
    return total / weight
