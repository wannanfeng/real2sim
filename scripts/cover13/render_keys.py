"""Shared display camera selection for real and simulated wrists."""
def active(n):
    return 0 if n<215 or 585<=n<769 else 1
