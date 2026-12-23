"""Signals measured in code: compression timing, QCPR, video motion, markers and mat zones."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from skillvideo_ai.rubric import MatSpec
from skillvideo_ai.signals.compression import analyse_compression_times, analyse_motion_signal
from skillvideo_ai.signals.markers import (
    ARUCO_DICTIONARY,
    MatLayout,
    MatMapper,
    ZoneEvent,
    count_zone_exits,
    find_attempt_card,
    zone_events,
)
from skillvideo_ai.signals.motion import vertical_motion_signal
from skillvideo_ai.signals.qcpr import QcprFormatError, estimate_offset, parse_qcpr_csv, summarise_qcpr


def _compression_wave(rate_cpm: float, seconds: float, fs: float = 30.0, start: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(start, start + seconds, 1.0 / fs)
    return times, np.sin(2 * np.pi * rate_cpm / 60.0 * times)


@pytest.mark.parametrize("rate", [80.0, 110.0, 130.0])
def test_motion_signal_rate_is_measured(rate: float) -> None:
    times, values = _compression_wave(rate, 30.0)
    analysis = analyse_motion_signal(times, values)
    assert analysis.has_compressions
    assert analysis.median_rate_cpm == pytest.approx(rate, abs=2.0)
    assert analysis.compression_count == pytest.approx(rate / 2, abs=3)


def test_motion_signal_finds_a_pause() -> None:
    first_t, first_v = _compression_wave(110.0, 20.0)
    second_t, second_v = _compression_wave(110.0, 20.0, start=26.0)
    times = np.concatenate([first_t, np.arange(20.0, 26.0, 1 / 30.0), second_t])
    values = np.concatenate([first_v, np.zeros(len(np.arange(20.0, 26.0, 1 / 30.0))), second_v])
    analysis = analyse_motion_signal(times, values)
    assert analysis.max_pause_s == pytest.approx(6.0, abs=0.8)
    assert analysis.share_in_range(100, 120) == pytest.approx(1.0, abs=0.1)


def test_noise_is_not_compressions() -> None:
    rng = np.random.default_rng(7)
    times = np.arange(0, 30, 1 / 30.0)
    analysis = analyse_motion_signal(times, rng.normal(0, 1, times.size))
    assert not analysis.has_compressions
    assert analysis.median_rate_cpm is None


def test_compression_times_give_rate_and_pauses() -> None:
    times = [i * 0.5 for i in range(30)] + [20 + i * 0.5 for i in range(30)]
    analysis = analyse_compression_times(times)
    assert analysis.compression_count == 60
    assert analysis.median_rate_cpm == pytest.approx(120.0, abs=1.0)
    assert analysis.max_pause_s == pytest.approx(5.5, abs=0.01)


def test_serialised_keys_are_camel_case() -> None:
    data = analyse_compression_times([i * 0.55 for i in range(40)]).to_dict()
    assert {"compressionCount", "medianRateCpm", "shareInTargetRange", "maxPauseS", "activeIntervals", "rateSamples"} <= set(data)


QCPR_CSV = "﻿time_ms,depth_mm,recoil_complete\n" + "\n".join(f"{1000 + i * 500},{52 + (i % 3)},{'yes' if i % 5 else 'no'}" for i in range(40))


def test_qcpr_csv_is_parsed() -> None:
    records = parse_qcpr_csv(QCPR_CSV)
    assert len(records) == 40
    assert records[0].time_s == pytest.approx(1.0)
    assert records[0].depth_mm == 52.0
    assert records[0].recoil_complete is False
    assert records[1].recoil_complete is True


def test_qcpr_needs_a_time_column() -> None:
    with pytest.raises(QcprFormatError):
        parse_qcpr_csv("depth_mm\n50\n")


def test_qcpr_minutes_and_centimetres() -> None:
    records = parse_qcpr_csv("time,depth_cm\n0:01.5,5.2\n1:00,4.8\n")
    assert [r.time_s for r in records] == [1.5, 60.0]
    assert [r.depth_mm for r in records] == [52.0, 48.0]


def test_offset_is_estimated_from_matching_compressions() -> None:
    qcpr_times = [i * 0.55 for i in range(50)]
    video_times = [t + 7.3 for t in qcpr_times]
    assert estimate_offset(video_times, qcpr_times) == pytest.approx(7.3, abs=0.06)


def test_offset_with_a_single_video_compression() -> None:
    assert estimate_offset([5.0], [1.0]) == pytest.approx(4.0, abs=0.06)


def test_unrelated_recordings_do_not_align() -> None:
    rng = np.random.default_rng(3)
    video = sorted(rng.uniform(0, 100, 60).tolist())
    qcpr = [i * 0.5 for i in range(60)]
    assert estimate_offset(video, qcpr) is None


def test_qcpr_summary_on_video_clock() -> None:
    summary = summarise_qcpr(parse_qcpr_csv(QCPR_CSV), offset_s=2.0)
    assert summary.compressions.compression_times_s[0] == pytest.approx(3.0)
    assert summary.depth_share_in_range(50, 60) == 1.0
    assert summary.full_recoil_share == pytest.approx(32 / 40)
    assert summary.to_dict()["offsetS"] == 2.0


def _moving_block_frames(rate_cpm: float, seconds: float, fps: float = 30.0) -> list[tuple[float, np.ndarray]]:
    rng = np.random.default_rng(11)
    texture = rng.integers(0, 255, (60, 80), dtype=np.uint8)
    frames = []
    for index in range(int(seconds * fps)):
        time_s = index / fps
        frame = np.full((240, 320), 40, dtype=np.uint8)
        top = int(90 + 12 * np.sin(2 * np.pi * rate_cpm / 60.0 * time_s))
        frame[top : top + 60, 120:200] = texture
        frames.append((time_s, frame))
    return frames


def test_video_motion_measures_compression_rate() -> None:
    times, values = vertical_motion_signal(_moving_block_frames(112.0, 12.0))
    analysis = analyse_motion_signal(times, values)
    assert analysis.median_rate_cpm == pytest.approx(112.0, abs=3.0)


def _qr_frame(text: str) -> np.ndarray:
    encoder = cv2.QRCodeEncoder.create()
    code = encoder.encode(text)
    code = cv2.resize(code, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    code = cv2.copyMakeBorder(code, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    frame = np.full((480, 640), 255, dtype=np.uint8)
    frame[: code.shape[0], : code.shape[1]] = code[:480, :640]
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_attempt_card_is_read_at_the_start() -> None:
    blank = np.full((480, 640, 3), 255, dtype=np.uint8)
    frames = [(0.0, blank), (1.5, _qr_frame("CS-ATTEMPT-42")), (2.0, blank)]
    sighting = find_attempt_card(frames)
    assert sighting is not None
    assert sighting.text == "CS-ATTEMPT-42"
    assert sighting.time_s == 1.5


def test_attempt_card_after_the_search_window_is_ignored() -> None:
    assert find_attempt_card([(30.0, _qr_frame("late"))]) is None


PX_PER_CM = 10


def _mat_frame() -> tuple[np.ndarray, MatLayout]:
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)
    canvas = np.full((500, 700), 255, dtype=np.uint8)
    centres_cm = {0: (5.0, 5.0), 1: (65.0, 5.0), 2: (65.0, 45.0), 3: (5.0, 45.0)}
    for marker_id, (x_cm, y_cm) in centres_cm.items():
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 60)
        x, y = int(x_cm * PX_PER_CM) - 30, int(y_cm * PX_PER_CM) - 30
        canvas[y : y + 60, x : x + 60] = marker
    spec = MatSpec(
        width_cm=70,
        height_cm=50,
        marker_centres_cm={str(k): v for k, v in centres_cm.items()},
        zones={"sterile": [(20.0, 10.0), (50.0, 10.0), (50.0, 40.0), (20.0, 40.0)]},
    )
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), MatLayout.from_spec(spec)


def test_mat_maps_pixels_to_centimetres_and_zones() -> None:
    frame, layout = _mat_frame()
    mapper = MatMapper.detect(frame, layout)
    assert mapper is not None
    ((x_cm, y_cm),) = mapper.to_mat([(350.0, 250.0)])
    assert (x_cm, y_cm) == pytest.approx((35.0, 25.0), abs=0.5)
    assert mapper.zone_of((35.0, 25.0)) == "sterile"
    assert mapper.zone_of((5.0, 25.0)) is None


def test_mat_needs_all_four_markers() -> None:
    frame, layout = _mat_frame()
    frame[0:120, 0:120] = 255
    assert MatMapper.detect(frame, layout) is None


def test_zone_exits_ignore_jitter() -> None:
    frame, layout = _mat_frame()
    mapper = MatMapper.detect(frame, layout)
    assert mapper is not None
    inside, outside = (350.0, 250.0), (100.0, 250.0)
    samples = [
        (0.0, "left", inside),
        (1.0, "left", outside),
        (1.2, "left", inside),  # 0.2 s: jitter
        (2.0, "left", outside),
        (3.0, "left", inside),  # 1 s out: an exit
        (4.0, "right", inside),
        (5.0, "right", outside),  # leaves and never returns
    ]
    events = zone_events(samples, mapper)
    assert count_zone_exits(events, "sterile") == 2


def test_zone_exit_counting_by_events() -> None:
    events = [
        ZoneEvent(time_s=1.0, point="a", zone=None, previous_zone="field"),
        ZoneEvent(time_s=3.0, point="a", zone="field", previous_zone=None),
    ]
    assert count_zone_exits(events, "field") == 1
    assert count_zone_exits(events, "field", min_outside_s=5.0) == 0
