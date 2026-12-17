import json
import math
import os

from vlnav.explore import ExploreRecorder
from vlnav.inventory import aggregate_tags, classify_layout, layout_segments, parse_tags


def test_recorder_saves_every_5m_and_on_turn(tmp_path):
    r = ExploreRecorder(str(tmp_path), every_m=5.0, every_deg=30.0)
    saved = []
    for k in range(0, 31):                                   # 30 m straight north, 1 m steps
        if r.update(float(k), 0.0, 0.0):
            saved.append(r.add(float(k), 0.0, 10.0, 0.0)["path_m"])
    assert saved == [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    assert r.update(30.0, 0.0, 35.0) is True                 # in-place 35 deg yaw triggers a frame
    r.add(30.0, 0.0, 10.0, 35.0)
    assert r.update(30.0, 0.0, 40.0) is False                # only 5 deg since the last saved frame


def test_marks_do_not_reset_distance_and_index_roundtrip(tmp_path):
    r = ExploreRecorder(str(tmp_path), every_m=5.0)
    assert r.update(0, 0, 0); r.add(0, 0, 10, 0)
    r.update(3, 0, 0); m = r.add(3, 0, 10, 0, "mark", 2)
    assert m["kind"] == "mark" and m["mark"] == 2 and m["stem"] is None
    assert r.update(5.2, 0, 0) is True                       # 5.2 m since the last SAVED frame (mark ignored)
    r.add(5.2, 0, 10, 0)
    rows = [json.loads(x) for x in open(r.write())]
    assert [x["i"] for x in rows] == [0, 1, 2] and rows[2]["stem"] == "f0002"


def test_parse_tags():
    assert parse_tags("A red-roof house, two trees; a parked car.") == ["red-roof house", "trees", "parked car"]
    assert parse_tags("") == [] and parse_tags(None) == []
    assert len(parse_tags(", ".join(f"thing{i}" for i in range(20)).replace("0", "a")) ) <= 8
    assert parse_tags("a very long noun phrase that is too long") == []          # > max_words dropped


def test_classify_layout():
    cases = {"T-junction": "t_junction", "a T junction ahead": "t_junction", "crossroads": "crossroads", "Straight road": "straight",
             "bend to the left": "bend_left", "a curve to the right": "bend_right", "fork": "fork", "dead end": "dead_end",
             "an intersection": "crossroads", "purple": "unknown"}
    for text, want in cases.items():
        assert classify_layout(text) == want, text


def test_aggregate_merges_plurals_and_ranges():
    frames = [{"i": 0, "path_m": 0.0, "tags": ["tree", "red house"]}, {"i": 1, "path_m": 5.0, "tags": ["trees"]},
              {"i": 2, "path_m": 10.0, "tags": ["red house", "car"]}, {"i": 3, "path_m": 15.0, "tags": ["red house"]}]
    rows = {r["tag"]: r for r in aggregate_tags(frames, min_frames=2)}
    assert set(rows) == {"tree", "red house"} and rows["tree"]["n_frames"] == 2          # trees merged into tree; singleton car dropped
    assert rows["red house"]["path_m_first"] == 0.0 and rows["red house"]["path_m_last"] == 15.0


def test_layout_segments_drop_blips():
    fr = [{"path_m": float(i), "layout": l} for i, l in enumerate(["straight", "straight", "straight", "t_junction", "straight", "straight", "bend_left", "bend_left"])]
    segs = layout_segments(fr, min_run=2)
    assert [s["layout"] for s in segs] == ["straight", "straight", "bend_left"]            # lone t_junction blip dropped


def test_condition_labels_score_and_gate():
    from vlnav.conditions import gate, label_frames, score
    pm = [float(x) for x in range(0, 100, 5)]                       # 20 frames
    labels = label_frames(pm, [(40, 60)], margin_m=5)
    assert labels[pm.index(40.0)] == 1 and labels[pm.index(60.0)] == 1
    assert labels[pm.index(35.0)] == 0 and labels[pm.index(65.0)] == 0          # margin band ignored
    assert labels[pm.index(30.0)] == -1 and labels[pm.index(70.0)] == -1
    ans = ["YES" if l == 1 else "NO" for l in labels]
    s = score(ans, labels)
    assert s["tpr"] == 1.0 and s["fpr"] == 0.0 and s["n_pos"] == 5 and s["n_neg"] == 13
    assert gate(s)[0] is True
    assert gate(s, min_pos=6)[1].startswith("not enough labelled frames")        # too few frames never passes
    bad = ["YES"] * len(labels)
    assert gate(score(bad, labels), min_pos=4)[1].startswith("false alarms")
    miss = ["NO"] * len(labels)
    assert gate(score(miss, labels), min_pos=4)[1].startswith("misses")


def test_ignore_ranges_and_region_crops():
    import numpy as np
    from vlnav.conditions import label_frames
    from vlnav.tiling import region_crop
    pm = [10.0, 50.0, 100.0, 140.0, 150.0]
    assert label_frames(pm, [(45, 60)], 5, ignore=[(130, 999)]) == [-1, 1, -1, 0, 0]
    img = np.arange(4 * 8, dtype=np.uint8).reshape(4, 8)
    assert region_crop(img, "right_half").shape == (4, 4) and region_crop(img, "right_half")[0, 0] == 4
    assert region_crop(img, "left_half")[0, -1] == 3 and region_crop(img, "center").shape == (4, 4)
    assert region_crop(img, "full") is img
    import pytest
    with pytest.raises(ValueError):
        region_crop(img, "top")
