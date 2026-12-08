"""Regression tests for the pipeline bugs found in the audit (README, "Pipeline Audit").

    uv run pytest
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from visdrone_yolo.evaluation import _inside_ignored_fraction, drop_ignored
from visdrone_yolo.inference import Detections, read_image, wbf_ensemble, wbf_merge

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def det(boxes, scores, classes) -> Detections:
    return Detections(np.array(boxes, float).reshape(-1, 4), np.array(scores, float), np.array(classes, int))


# --- Weighted Boxes Fusion -------------------------------------------------------------------------------------

def test_wbf_merge_keeps_max_score_and_averages_coordinates():
    # A confident tile box and a weak full-frame duplicate: the score must not be diluted (the fixed bug).
    out = wbf_merge(det([[0, 0, 10, 10], [1, 1, 11, 11]], [0.9, 0.1], [0, 0]), iou_thr=0.55)
    assert len(out.scores) == 1
    assert out.scores[0] == pytest.approx(0.9)
    assert out.boxes[0] == pytest.approx([0.1, 0.1, 10.1, 10.1])


def test_wbf_merge_never_fuses_across_classes():
    out = wbf_merge(det([[0, 0, 10, 10], [0, 0, 10, 10]], [0.9, 0.8], [0, 1]), iou_thr=0.55)
    assert sorted(out.classes.tolist()) == [0, 1]


def test_wbf_merge_empty_input():
    assert len(wbf_merge(Detections.empty(), iou_thr=0.55).scores) == 0


def test_wbf_ensemble_scores_average_over_models():
    a, b = det([[0, 0, 10, 10]], [0.8], [3]), det([[0, 0, 10, 10]], [0.4], [3])
    out = wbf_ensemble([a, b], iou_thr=0.6)
    assert out.scores.tolist() == pytest.approx([0.6])


def test_wbf_ensemble_duplicates_from_one_model_do_not_raise_the_score():
    a = det([[0, 0, 10, 10], [0, 0, 10, 10.5]], [0.8, 0.7], [3, 3])
    out = wbf_ensemble([a, Detections.empty()], iou_thr=0.6)
    assert out.scores.tolist() == pytest.approx([0.4])  # max of model A only, over two models


def test_wbf_ensemble_box_seen_by_one_model_is_halved():
    out = wbf_ensemble([det([[0, 0, 10, 10]], [0.8], [0]), det([[50, 50, 60, 60]], [0.6], [0])], iou_thr=0.6)
    assert sorted(out.scores.tolist()) == pytest.approx([0.3, 0.4])


# --- Ignored regions (official protocol) ------------------------------------------------------------------------

def test_inside_ignored_fraction_inside_outside_and_at_edge():
    regions = [[0, 0, 50, 50]]
    boxes = np.array([[10, 10, 20, 20], [60, 60, 10, 10], [40, 0, 20, 10], [90, 90, 10, 10]], float)
    frac = _inside_ignored_fraction(boxes, regions, width=100, height=100)
    assert frac == pytest.approx([1.0, 0.0, 0.5, 0.0])


def test_drop_ignored_uses_half_coverage_threshold():
    gt = {"images": [{"id": 0, "width": 100, "height": 100}], "ignore": {0: [[0, 0, 50, 100]]}}
    items = [{"image_id": 0, "bbox": [40, 0, 20, 10]},   # exactly half covered: kept
             {"image_id": 0, "bbox": [38, 0, 20, 10]},   # 60% covered: dropped
             {"image_id": 0, "bbox": [70, 0, 20, 10]}]   # outside: kept
    kept = drop_ignored(items, gt)
    assert [k["bbox"][0] for k in kept] == [40, 70]


# --- Bootstrap p-value -------------------------------------------------------------------------------------------

def test_bootstrap_p_value_is_never_zero():
    p_two_sided = _script("bootstrap_ci").p_two_sided
    assert p_two_sided(np.full(1000, 0.01)) == pytest.approx(2 / 1001)
    assert p_two_sided(np.r_[np.full(500, -0.01), np.full(500, 0.01)]) == 1.0


# --- Consensus audit ---------------------------------------------------------------------------------------------

def test_consensus_pairs_boxes_one_to_one():
    ensemble_eval = _script("ensemble_eval")
    a = det([[0, 0, 10, 10], [0, 0, 10, 10.5]], [0.9, 0.8], [0, 0])  # duplicate pair in A
    b = det([[0, 0, 10, 10]], [0.9], [0])
    assert ensemble_eval._agreement_stats(a, b, conf=0.25) == (1, 2, 1, 1)


# --- I/O ---------------------------------------------------------------------------------------------------------

def test_read_image_raises_for_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_image(tmp_path / "missing.jpg")
