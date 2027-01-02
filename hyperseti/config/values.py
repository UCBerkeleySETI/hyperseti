"""Reading values from a config: the ``'auto'`` marker, and values derived from several options."""
from __future__ import annotations

AUTO = 'auto'


def is_auto(val: object) -> bool:
    """True for the ``'auto'`` marker, or ``None`` (its input alias): derive the value from the data."""
    return val is None or (isinstance(val, str) and val == AUTO)


def none_if_auto(val: object) -> object:
    """``None`` for ``'auto'`` (or ``None``), else ``val``: for functions that take ``None`` as 'derive it'."""
    return None if is_auto(val) else val


def drift_plan(config: dict) -> str:
    """The drift plan of a config, with ``'auto'`` resolved from the kernel.

    ``'auto'`` is ``'hybrid'`` for the ``jetsum`` kernel, which shares sums between the trials of that
    plan. The other kernels sum every trial separately, so they get ``'stepped'``, which has about
    half as many trials.

    Args:
        config (dict): Pipeline config; reads ``dedoppler.plan`` and ``dedoppler.kernel``.

    Returns:
        str: ``'hybrid'``, ``'stepped'`` or ``'optimal'``.
    """
    dd_conf = config.get('dedoppler', {})
    plan = dd_conf.get('plan')
    if not is_auto(plan):
        return plan
    return 'hybrid' if dd_conf.get('kernel') == 'jetsum' else 'stepped'


#: Most boxcar widths that jetsum can search in one pass (its widest is 1024 channels)
JETSUM_MAX_BOXCARS = 11


def boxcar_widths(config: dict) -> list[int]:
    """Boxcar trial widths (channels) for a canonical config.

    Args:
        config (dict): Pipeline config; reads ``dedoppler.boxcar_search``.

    Returns:
        list[int]: ``[1]`` when the boxcar search is off, else ``[1, 2, 4, ...,
        2 ** (n_trials - 1)]``.
    """
    bs = config.get('dedoppler', {}).get('boxcar_search', {}) or {}
    n_trials = int(bs.get('n_trials', 1) or 1) if bs.get('enabled') else 1
    return [2 ** ii for ii in range(n_trials)]


def max_boxcar(config: dict) -> int:
    """Widest boxcar trial (channels) for a canonical config (see ``boxcar_widths``)."""
    return boxcar_widths(config)[-1]


def lorentzian_widths(config: dict) -> list[int] | None:
    """Lorentzian template FWHM widths (channels) when ``dedoppler.jetsum.lorentzian`` is active, else None.

    Args:
        config (dict): Pipeline config; reads ``dedoppler.kernel`` and ``dedoppler.jetsum.lorentzian``.

    Returns:
        list[int] | None: Width list when ``dedoppler.kernel == 'jetsum'`` and Lorentzian search is enabled,
        else ``None``.
    """
    dd = config.get('dedoppler', {}) or {}
    if dd.get('kernel') != 'jetsum':
        return None
    ls = (dd.get('jetsum', {}) or {}).get('lorentzian', {}) or {}
    if not ls.get('enabled'):
        return None
    return [int(w) for w in ls.get('widths', [1, 3, 8, 20, 50, 120])]


def max_search_width(config: dict) -> int:
    """Effective widest intrinsic filter width (channels) for gulp overlap and injection spacing.

    Returns ``max_boxcar(config)`` for boxcar searches, or ``4 * max(lorentzian_widths)`` when
    the Lorentzian bank is active (covering >95% of a Lorentzian profile's energy).
    """
    lw = lorentzian_widths(config)
    if lw is not None:
        return max(max_boxcar(config), 4 * max(lw))
    return max_boxcar(config)


def comb_blanking_active(config: dict) -> bool:
    """True if combs are searched for: comb blanking is part of iterative blanking."""
    hs_conf = config.get('hitsearch', {})
    ib_conf = hs_conf.get('iterative_blanking', {})
    return (
        bool(hs_conf.get('comb_blanking', {}).get('enabled', False))
        and bool(ib_conf.get('enabled', False))
        and int(ib_conf.get('max_iter', 16)) > 1
    )
