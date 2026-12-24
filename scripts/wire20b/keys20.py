def active(frame):
    return int(222<=frame<303 or 371<=frame<421)
def station(n):
    if n<222 or 303<=n<371:return 'Cable'
    if n<303:return 'Lift'
    if n<494:return 'Pass'
    if n<544 or n>=666:return 'Socket'
    return 'Detail'
