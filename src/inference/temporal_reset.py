"""
src/inference/temporal_reset.py
---------------------------------
Utilities for configurable temporal autoregression reset during inference.


Overview
--------
Without a reset, the autoregressive temporal conditioning runs from the first
to the last timestep in the inference window.  With a reset, the temporal
condition ``y_prev`` is re-initialised at the start of each calendar block or
every N hours since the first sample: with the clean ICON target of the
previous hour (teacher-forcing experiments), pure Gaussian noise otherwise, or
the noised previous prediction (soft reset).

Two anchor strategies are supported:

  ``"calendar"``
      Blocks are aligned to the Unix epoch (1970-01-01 00:00 UTC).
      This gives natural midnight resets for ``"1D"`` / ``"24H"``, six-hourly
      resets for ``"6H"``, etc.  A new block starts at the *first hour* that
      falls in the new block, so for ``"1D"`` the reset happens at 00:00.

  ``"rolling"``
      Reset every N hours since the very first timestep in the inference window
      (``first_ts``).  Useful for irregular or custom-offset datasets.

Interval format
---------------
Any of the following strings are accepted (case-insensitive):

  ``"6H"``   ``"12H"``   ``"1D"``   ``"2D"``   ``"7D"``   ``"168H"``

or a plain integer / float, interpreted as hours.

``None``, ``"null"``, or ``"disabled"`` disables all scheduled resets
(pure autoregression to the end of the dataset).
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Interval parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_reset_interval(interval: "str | int | float | None") -> "float | None":
    """
    Parse an interval specification into a number of hours.

    Parameters
    ----------
    interval : str | int | float | None
        - ``None`` / ``"null"`` / ``"disabled"`` → returns ``None`` (no reset)
        - ``"6H"``  → 6.0
        - ``"1D"``  → 24.0
        - ``"7D"``  → 168.0
        - plain int/float → interpreted as hours

    Returns
    -------
    float | None

    Raises
    ------
    ValueError when the format cannot be parsed.
    """
    if interval is None:
        return None
    if isinstance(interval, (int, float)):
        h = float(interval)
        if h <= 0:
            raise ValueError(f"reset interval must be positive, got {h}")
        return h
    s = str(interval).strip().upper()
    if s in ("", "NULL", "NONE", "DISABLED", "FALSE", "0"):
        return None
    # e.g. "6H" or "6.5H"
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]*)?)H", s)
    if m:
        h = float(m.group(1))
        if h <= 0:
            raise ValueError(f"reset interval must be positive, got '{interval}'")
        return h
    # e.g. "1D" or "2.5D"
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]*)?)D", s)
    if m:
        d = float(m.group(1))
        if d <= 0:
            raise ValueError(f"reset interval must be positive, got '{interval}'")
        return d * 24.0
    raise ValueError(
        f"Cannot parse reset interval '{interval}'. "
        "Accepted formats: '6H', '12H', '1D', '2D', '7D', '168H', or a plain number of hours."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Calendar-block helper
# ─────────────────────────────────────────────────────────────────────────────

_NS_PER_HOUR: int = int(3_600 * 1_000_000_000)   # nanoseconds in one hour


def _calendar_block(ts: np.datetime64, interval_hours: float) -> int:
    """
    Return the zero-based calendar block index for *ts*.

    Blocks are aligned to 1970-01-01 00:00 UTC.  For ``interval_hours=24``
    this gives one block per calendar day, starting at midnight UTC.

    Parameters
    ----------
    ts             : numpy datetime64 scalar (any unit)
    interval_hours : positive number of hours per block (e.g. 6, 12, 24, 168)

    Returns
    -------
    int — block index (monotonically non-decreasing with time)
    """
    ns = int(np.datetime64(ts, "ns").view(np.int64))
    hours_since_epoch = ns / _NS_PER_HOUR
    return int(hours_since_epoch // interval_hours)


# ─────────────────────────────────────────────────────────────────────────────
# Reset decision
# ─────────────────────────────────────────────────────────────────────────────

def should_reset_temporal(
    current_ts: np.datetime64,
    prev_ts: "Optional[np.datetime64]",
    interval_hours: "float | None",
    anchor: str = "calendar",
    first_ts: "Optional[np.datetime64]" = None,
) -> bool:
    """
    Decide whether the autoregressive state should be re-initialised before processing
    *current_ts*.

    Parameters
    ----------
    current_ts     : timestamp of the sample about to be processed
    prev_ts        : timestamp of the last processed sample, or ``None`` when
                     no predecessor exists (first sample, or after a data gap).
                     When ``None``, the function always returns ``True``.
    interval_hours : scheduled reset interval in hours.  ``None`` disables
                     scheduled resets (only ``prev_ts is None`` resets).
    anchor         : ``"calendar"`` — blocks aligned to Unix epoch (midnight for 1D/24H)
                     ``"rolling"``  — blocks relative to *first_ts*
    first_ts       : required for ``anchor="rolling"``; ignored for ``"calendar"``.

    Returns
    -------
    bool

    Examples
    --------
    >>> import numpy as np
    >>> t0 = np.datetime64("2021-08-01T00:00", "ns")
    >>> t1 = np.datetime64("2021-08-01T01:00", "ns")
    >>> t2 = np.datetime64("2021-08-02T00:00", "ns")
    >>> should_reset_temporal(t0, None,  24.0)   # first sample → True
    True
    >>> should_reset_temporal(t1, t0,   24.0)   # same calendar day → False
    False
    >>> should_reset_temporal(t2, t1,   24.0)   # new calendar day → True
    True
    >>> should_reset_temporal(t1, t0,   None)   # no scheduled reset → False
    False
    """
    # ── First sample (or after a gap): always reset ───────────────────────
    if prev_ts is None:
        return True

    # ── No scheduled reset: only gaps trigger resets ─────────────────────
    if interval_hours is None:
        return False

    # ── Calendar anchor: aligned to Unix epoch ────────────────────────────
    if anchor == "calendar":
        return _calendar_block(current_ts, interval_hours) > _calendar_block(prev_ts, interval_hours)

    # ── Rolling anchor: relative to first_ts ─────────────────────────────
    elif anchor == "rolling":
        if first_ts is None:
            raise ValueError("anchor='rolling' requires first_ts to be provided.")
        ns_per_h = float(_NS_PER_HOUR)
        elapsed_cur  = (int(np.datetime64(current_ts, "ns").view(np.int64)) -
                        int(np.datetime64(first_ts,   "ns").view(np.int64))) / ns_per_h
        elapsed_prev = (int(np.datetime64(prev_ts,    "ns").view(np.int64)) -
                        int(np.datetime64(first_ts,   "ns").view(np.int64))) / ns_per_h
        return int(elapsed_cur // interval_hours) > int(elapsed_prev // interval_hours)

    else:
        raise ValueError(
            f"Unknown anchor strategy '{anchor}'. Supported: 'calendar', 'rolling'."
        )
