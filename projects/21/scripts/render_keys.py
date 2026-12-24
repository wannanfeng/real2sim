"""Frame-locked display only. Back view for hands and rack looks toward the robot bases."""
KEYS=[0,80,145,162,180,240,350,421,515,520,530,550,600,635,660,700,745,750,780,825,830,840,850,855,870,915,930,945,965,1020,1035,1100,1135,1150,1175,1195,1220,1260,1300,1310]
def active(n):return 0 if 390<=n<552 or 694<=n<741 or 875<=n<1010 or n>=1222 else 1
def close(n):
    if n<202:return 'PickA'
    if 377<=n<562 or 667<=n<782 or 965<=n<1045:return 'Handoff'
    if 884<=n<965:return 'PickB'
    if 202<=n<377 or 562<=n<667:return 'Wide'
    return 'Profile'
