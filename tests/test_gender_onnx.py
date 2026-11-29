"""Tests for the InsightFace genderage ONNX gender path.

The old Caffe gender net is gone: gender is now read from
``genderage.onnx`` (input 96x96, output ``[female_logit, male_logit, age/100]``).
InsightFace maps ``argmax(pred[:2]) == 1`` to ``M``, so index 0 is Female.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from face_recognition.services.face_service import gender_crop
from face_recognition.services.gender import classify_genderage, softmax_pair

# ---- softmax ------------------------------------------------------------

def test_softmax_pair_normalizes_and_orders():
    pa, pb = softmax_pair(2.0, -1.0)
    assert pa + pb == pytest.approx(1.0)
    assert pa > pb


def test_softmax_pair_is_stable_for_large_logits():
    pa, pb = softmax_pair(900.0, 900.0)
    assert pa == pytest.approx(0.5)
    assert pb == pytest.approx(0.5)


def test_softmax_pair_rejects_non_finite():
    assert all(math.isnan(v) for v in softmax_pair(float("nan"), 0.0))
    assert all(math.isnan(v) for v in softmax_pair(float("inf"), 0.0))


# ---- logit -> label mapping --------------------------------------------

def test_classify_genderage_reads_male_from_second_logit():
    """[female, male, age] — a strongly positive second logit is Male."""
    label, pct = classify_genderage([-2.9, 2.9, 0.26], 0.70)
    assert label == "Male"
    assert pct == "100%"


def test_classify_genderage_reads_female_from_first_logit():
    label, pct = classify_genderage([2.82, -2.82, 0.35], 0.70)
    assert label == "Female"
    assert pct == "100%"


def test_classify_genderage_low_confidence_reports_unknown_with_percent():
    label, pct = classify_genderage([0.0, 0.2, 0.30], 0.70)
    assert label == "Unknown"
    assert pct == "55%"


def test_classify_genderage_ignores_age_element():
    assert classify_genderage([3.0, -3.0, 0.01], 0.70)[0] == "Female"
    assert classify_genderage([3.0, -3.0, 0.99], 0.70)[0] == "Female"


@pytest.mark.parametrize("logits", [None, [], [1.0], [float("nan"), 1.0, 0.3],
                                    [1.0, float("-inf"), 0.3]])
def test_classify_genderage_degrades_to_unknown(logits):
    assert classify_genderage(logits, 0.70) == ("Unknown", "")


def test_classify_genderage_accepts_numpy_result():
    preds = np.array([[[2.8, -2.8, 0.34]]], dtype=np.float32).reshape(-1)
    assert classify_genderage(preds, 0.70)[0] == "Female"


# ---- crop geometry (InsightFace face_align.transform) -------------------

def test_gender_crop_is_square_at_requested_size():
    img = np.zeros((480, 640, 3), np.uint8)
    crop = gender_crop(img, (100, 100, 80, 80), 96)
    assert crop is not None
    assert crop.shape == (96, 96, 3)


def test_gender_crop_centres_face_and_uses_1_5x_window():
    """Side = max(w,h)*1.5, so the bbox centre maps to the crop centre."""
    img = np.zeros((480, 640, 3), np.uint8)
    rect = (100, 100, 80, 80)  # centre (140, 140)
    img[140, 140] = (255, 255, 255)
    img[140, 199] = (255, 255, 255)  # +59 px = right edge of the 120 px window
    crop = gender_crop(img, rect, 96)
    assert crop[48, 48].max() > 0          # centre stays centre
    assert crop[48, 95].max() > 0          # 120 px window => 59 px maps to ~95
    assert crop[48, 0].max() == 0          # outside the window is black


def test_gender_crop_uses_longer_side_for_non_square_box():
    img = np.zeros((480, 640, 3), np.uint8)
    img[140, 140] = (255, 255, 255)
    wide = gender_crop(img, (100, 110, 80, 60), 96)
    assert wide is not None and wide[48, 48].max() > 0


@pytest.mark.parametrize("rect", [(0, 0, 0, 0), (0, 0, -5, 10)])
def test_gender_crop_rejects_degenerate_rect(rect):
    img = np.zeros((480, 640, 3), np.uint8)
    assert gender_crop(img, rect, 96) is None


def test_gender_crop_pads_border_without_crashing():
    img = np.zeros((480, 640, 3), np.uint8)
    crop = gender_crop(img, (0, 0, 60, 60), 96)  # centre on the image corner
    assert crop is not None and crop.shape == (96, 96, 3)
