"""Chest-compression rate, count and pauses from a periodic motion signal.

The input is any one-dimensional signal that rises and falls once per
compression: the vertical optical flow of the rescuer's arms (see
``motion.py``) or a wrist landmark's height. The analysis is deterministic
and needs only numpy and scipy, so the same code can run on the server and
be mirrored on the phone.

Method:
1. Resample to a uniform grid (browser recordings have variable frame rates).
2. Band-pass to 45-210 compressions per minute.
3. Slide a 5 s window; a window is "compressing" when its autocorrelation
   has a clear peak at a lag inside that band. The lag gives the rate.
4. Count compressions as signal peaks inside compressing windows.
5. A pause is a gap of more than ``pause_threshold_s`` between consecutive
   compressions, between the first and the last compression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

SECONDS_PER_MINUTE = 60.0
MIN_RATE_CPM = 45.0
MAX_RATE_CPM = 210.0
DEFAULT_WINDOW_S = 5.0
DEFAULT_HOP_S = 0.5
DEFAULT_MIN_PERIODICITY = 0.45
DEFAULT_PAUSE_THRESHOLD_S = 2.0
_MIN_SAMPLES = 8
_MIN_PEAK_PROMINENCE_SHARE = 0.25
_FILTER_ORDER = 2
_NYQUIST_MARGIN = 0.9


@dataclass(frozen=True)
class Interval:
    """A closed time interval in seconds from the start of the recording."""

    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        """Length of the interval in seconds."""
        return self.end_s - self.start_s

    def contains(self, time_s: float) -> bool:
        """Return True when ``time_s`` lies inside the interval."""
        return self.start_s <= time_s <= self.end_s


@dataclass(frozen=True)
class RateSample:
    """Compression rate estimated for the window centred on ``time_s``."""

    time_s: float
    rate_cpm: float


@dataclass(frozen=True)
class CompressionAnalysis:
    """Result of analysing one attempt's compressions."""

    source: str
    compression_times_s: tuple[float, ...]
    rate_samples: tuple[RateSample, ...]
    active_intervals: tuple[Interval, ...]
    pauses: tuple[Interval, ...]

    @property
    def compression_count(self) -> int:
        """Number of compressions detected."""
        return len(self.compression_times_s)

    @property
    def has_compressions(self) -> bool:
        """True when at least one compressing window was found."""
        return bool(self.rate_samples)

    @property
    def median_rate_cpm(self) -> float | None:
        """Median rate over compressing windows, or None if there were none."""
        if not self.rate_samples:
            return None
        return float(np.median([sample.rate_cpm for sample in self.rate_samples]))

    def share_in_range(self, low_cpm: float, high_cpm: float) -> float | None:
        """Share of compressing windows whose rate lies in ``[low_cpm, high_cpm]``."""
        if not self.rate_samples:
            return None
        inside = sum(1 for sample in self.rate_samples if low_cpm <= sample.rate_cpm <= high_cpm)
        return inside / len(self.rate_samples)

    @property
    def max_pause_s(self) -> float | None:
        """Longest pause between compressions, 0.0 if none, None without compressions."""
        if not self.compression_times_s:
            return None
        if not self.pauses:
            return 0.0
        return max(pause.duration_s for pause in self.pauses)

    def to_dict(self, target_low_cpm: float = 100.0, target_high_cpm: float = 120.0) -> dict[str, object]:
        """Serialise for the job result."""
        share = self.share_in_range(target_low_cpm, target_high_cpm)
        median = self.median_rate_cpm
        return {
            "source": self.source,
            "compressionCount": self.compression_count,
            "medianRateCpm": None if median is None else round(median, 1),
            "shareInTargetRange": None if share is None else round(share, 3),
            "targetRangeCpm": [target_low_cpm, target_high_cpm],
            "maxPauseS": None if self.max_pause_s is None else round(self.max_pause_s, 2),
            "pauses": [{"startS": round(p.start_s, 2), "endS": round(p.end_s, 2)} for p in self.pauses],
            "activeIntervals": [{"startS": round(i.start_s, 2), "endS": round(i.end_s, 2)} for i in self.active_intervals],
            "rateSamples": [{"timeS": round(s.time_s, 2), "rateCpm": round(s.rate_cpm, 1)} for s in self.rate_samples],
        }


def empty_analysis(source: str) -> CompressionAnalysis:
    """Analysis for a recording where no compressions could be measured."""
    return CompressionAnalysis(source=source, compression_times_s=(), rate_samples=(), active_intervals=(), pauses=())


def _uniform(times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Resample an irregular signal onto a uniform grid at its median sample rate."""
    steps = np.diff(times)
    positive = steps[steps > 0]
    if positive.size == 0:
        msg = "Signal timestamps must increase."
        raise ValueError(msg)
    fs = 1.0 / float(np.median(positive))
    grid = np.arange(times[0], times[-1], 1.0 / fs)
    return grid, np.interp(grid, times, values), fs


def _bandpass(values: np.ndarray, fs: float) -> np.ndarray:
    """Zero-phase band-pass to the plausible compression band."""
    nyquist = fs / 2.0
    low_hz = MIN_RATE_CPM / SECONDS_PER_MINUTE
    high_hz = min(MAX_RATE_CPM / SECONDS_PER_MINUTE, nyquist * _NYQUIST_MARGIN)
    if high_hz <= low_hz:
        msg = f"Sample rate {fs:.1f} Hz is too low to measure compressions."
        raise ValueError(msg)
    sos = sps.butter(_FILTER_ORDER, [low_hz / nyquist, high_hz / nyquist], btype="band", output="sos")
    return sps.sosfiltfilt(sos, values - np.mean(values))


def _window_rate(window: np.ndarray, fs: float, min_periodicity: float) -> float | None:
    """Rate in cpm for one window, or None when the window is not periodic."""
    centred = window - np.mean(window)
    energy = float(np.dot(centred, centred))
    if energy <= 0.0:
        return None
    autocorr = np.correlate(centred, centred, mode="full")[centred.size - 1 :] / energy
    lag_min = max(1, int(np.floor(fs * SECONDS_PER_MINUTE / MAX_RATE_CPM)))
    lag_max = min(autocorr.size - 2, int(np.ceil(fs * SECONDS_PER_MINUTE / MIN_RATE_CPM)))
    if lag_max <= lag_min:
        return None
    best = lag_min + int(np.argmax(autocorr[lag_min : lag_max + 1]))
    if autocorr[best] < min_periodicity:
        return None
    # Parabolic interpolation around the peak for sub-sample precision.
    left, centre, right = autocorr[best - 1], autocorr[best], autocorr[best + 1]
    denominator = left - 2.0 * centre + right
    offset = 0.0 if denominator == 0 else 0.5 * (left - right) / denominator
    lag = best + float(np.clip(offset, -0.5, 0.5))
    return SECONDS_PER_MINUTE * fs / lag


def _merge_windows(starts: list[float], window_s: float) -> list[Interval]:
    """Merge overlapping compressing windows into active intervals."""
    merged: list[Interval] = []
    for start in sorted(starts):
        end = start + window_s
        if merged and start <= merged[-1].end_s:
            merged[-1] = Interval(merged[-1].start_s, max(merged[-1].end_s, end))
        else:
            merged.append(Interval(start, end))
    return merged


def analyse_motion_signal(
    times_s: np.ndarray | list[float],
    values: np.ndarray | list[float],
    *,
    window_s: float = DEFAULT_WINDOW_S,
    hop_s: float = DEFAULT_HOP_S,
    min_periodicity: float = DEFAULT_MIN_PERIODICITY,
    pause_threshold_s: float = DEFAULT_PAUSE_THRESHOLD_S,
    source: str = "video_motion",
) -> CompressionAnalysis:
    """Measure compressions in a motion signal that oscillates once per compression.

    Args:
        times_s: Sample times in seconds, increasing.
        values: Signal values, one per time.
        window_s: Analysis window for the rate estimate.
        hop_s: Step between windows.
        min_periodicity: Normalised autocorrelation a window needs to count as compressing.
        pause_threshold_s: Gap between compressions that counts as a pause.
        source: Label stored with the result.

    Returns:
        The compression analysis; empty when the signal is too short or flat.
    """
    times = np.asarray(times_s, dtype=float)
    signal_values = np.asarray(values, dtype=float)
    if times.shape != signal_values.shape:
        msg = "times_s and values must have the same length."
        raise ValueError(msg)
    if times.size < _MIN_SAMPLES:
        return empty_analysis(source)

    grid, uniform_values, fs = _uniform(times, signal_values)
    window = round(window_s * fs)
    hop = max(1, round(hop_s * fs))
    if grid.size < window or window < _MIN_SAMPLES:
        return empty_analysis(source)
    filtered = _bandpass(uniform_values, fs)

    rate_samples: list[RateSample] = []
    window_starts: list[float] = []
    for begin in range(0, grid.size - window + 1, hop):
        rate = _window_rate(filtered[begin : begin + window], fs, min_periodicity)
        if rate is None:
            continue
        start_time = float(grid[begin])
        window_starts.append(start_time)
        rate_samples.append(RateSample(time_s=start_time + window_s / 2.0, rate_cpm=rate))

    if not rate_samples:
        return empty_analysis(source)
    active = _merge_windows(window_starts, window_s)

    in_active = np.zeros(grid.size, dtype=bool)
    for interval in active:
        in_active |= (grid >= interval.start_s) & (grid <= interval.end_s)
    amplitude = float(np.percentile(np.abs(filtered[in_active]), 95))
    peaks, _ = sps.find_peaks(
        filtered,
        distance=max(1, int(fs * SECONDS_PER_MINUTE / MAX_RATE_CPM)),
        prominence=amplitude * _MIN_PEAK_PROMINENCE_SHARE,
    )
    compression_times = tuple(float(grid[p]) for p in peaks if in_active[p])

    pauses = tuple(Interval(first, second) for first, second in zip(compression_times, compression_times[1:]) if second - first > pause_threshold_s)
    return CompressionAnalysis(
        source=source,
        compression_times_s=compression_times,
        rate_samples=tuple(rate_samples),
        active_intervals=tuple(active),
        pauses=pauses,
    )


def analyse_compression_times(
    compression_times_s: list[float],
    *,
    pause_threshold_s: float = DEFAULT_PAUSE_THRESHOLD_S,
    source: str = "qcpr",
) -> CompressionAnalysis:
    """Build an analysis from known compression times, such as a QCPR export.

    The rate for each compression is taken from the interval to the next one,
    ignoring intervals that are pauses.
    """
    times = sorted(float(t) for t in compression_times_s)
    if not times:
        return empty_analysis(source)
    samples = tuple(RateSample(time_s=(first + second) / 2.0, rate_cpm=SECONDS_PER_MINUTE / (second - first)) for first, second in zip(times, times[1:]) if 0 < second - first <= pause_threshold_s)
    pauses = tuple(Interval(first, second) for first, second in zip(times, times[1:]) if second - first > pause_threshold_s)
    active: list[Interval] = []
    for time_s in times:
        if active and time_s - active[-1].end_s <= pause_threshold_s:
            active[-1] = Interval(active[-1].start_s, time_s)
        else:
            active.append(Interval(time_s, time_s))
    return CompressionAnalysis(
        source=source,
        compression_times_s=tuple(times),
        rate_samples=samples,
        active_intervals=tuple(active),
        pauses=pauses,
    )
