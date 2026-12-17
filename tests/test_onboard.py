"""Onboard lightweight AI: colour classification, tracking, the detector -> colour -> tracker chain and the blob adapter."""
import numpy as np

from vlnav.onboard import (Detection, IouTracker, ListBackend, OnboardPerception, RawDet, classify_colour, iou, side_of, to_blobs)
from vlnav.redblob import red_blobs


def scene(boxes, bg=(120, 125, 120)):
    """grey asphalt-like background with filled BGR rectangles (x1, y1, x2, y2, bgr)."""
    img = np.full((480, 640, 3), bg, np.uint8)
    for x1, y1, x2, y2, col in boxes:
        img[y1:y2, x1:x2] = col
    return img


RED, BLUE, WHITE, BLACK, GREEN = (30, 30, 200), (200, 60, 30), (245, 245, 245), (15, 15, 15), (40, 180, 40)


def test_colour_names_for_flat_colours():
    for col, name in ((RED, "red"), (BLUE, "blue"), (WHITE, "white"), (BLACK, "black"), (GREEN, "green")):
        img = scene([(100, 100, 200, 160, col)])
        got, fr, px = classify_colour(img, (100, 100, 200, 160))
        assert got == name and fr[name] > 0.95 and px[name] == 100 * 60, (name, got, fr)


def test_a_red_car_in_a_loose_box_is_still_red_but_asphalt_alone_is_grey():
    img = scene([(130, 120, 170, 140, RED)])                      # 800 red px in a 120 x 80 box = 8 %: a dark car in a loose box is still red
    assert classify_colour(img, (100, 100, 220, 180))[0] == "red"
    img = scene([(130, 120, 136, 125, RED)])                      # 30 px (0.3 %): a stray red pixel group is not a red car
    assert classify_colour(img, (100, 100, 220, 180))[0] == "grey"
    img = scene([(120, 110, 190, 150, RED)])                      # 2800 px of 9600 = 29 %
    name, fr, px = classify_colour(img, (100, 100, 220, 180))
    assert name == "red" and 0.25 < fr["red"] < 0.35


def test_red_agrees_with_the_blob_recogniser_threshold():
    img = scene([(300, 200, 340, 230, RED)])
    blob_area = red_blobs(img)[0]["area"]
    _, _, px = classify_colour(img, (290, 190, 350, 240))
    assert abs(px["red"] - blob_area) <= 0.1 * blob_area


def test_degenerate_box_is_unknown():
    assert classify_colour(scene([]), (700, 10, 710, 20))[0] == "unknown"


def test_iou_and_side():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert [side_of(x) for x in (0.1, 0.4, 0.5, 0.6, 0.9)] == ["left", "centre", "centre", "centre", "right"]


def det(x1, y1, x2, y2, label="car", conf=0.8):
    return Detection(label, conf, x1, y1, x2, y2, 640, 480)


def test_tracker_keeps_ids_through_motion_and_growth():
    tr = IouTracker()
    ids = []
    for k in range(6):                                           # a car approaching: the box moves down and grows each frame
        d = tr.update([det(300 + 4 * k, 200 + 12 * k, 330 + 8 * k, 220 + 20 * k)])[0]
        ids.append((d.track_id, d.age))
    assert [i for i, _ in ids] == [1] * 6 and [a for _, a in ids] == [1, 2, 3, 4, 5, 6]


def test_tracker_two_cars_new_track_and_expiry():
    tr = IouTracker(max_miss=2)
    a = tr.update([det(50, 200, 100, 240), det(500, 200, 560, 250)])
    assert sorted(d.track_id for d in a) == [1, 2]
    b = tr.update([det(52, 202, 102, 242)])                      # the right car is missed once: its track must survive
    assert b[0].track_id == a[0].track_id and 2 in tr.tracks
    tr.update([]); tr.update([])                                 # missed 3 times in total (> max_miss) -> dropped
    assert 2 not in tr.tracks
    c = tr.update([det(500, 200, 560, 250)])
    assert c[0].track_id == 3 and c[0].age == 1                  # a re-appearing car is a NEW track, never a recycled id


def test_tracker_does_not_swap_ids_of_neighbouring_cars():
    tr = IouTracker()
    tr.update([det(100, 200, 160, 250), det(400, 200, 460, 250)])
    d = tr.update([det(404, 204, 464, 254), det(104, 204, 164, 254)])      # order reversed in the output
    assert {round(x.cx, 1): x.track_id for x in d} == {0.2: 1, 0.7: 2}


def test_onboard_chain_filters_label_confidence_and_adds_colour_track_latency():
    img = scene([(100, 200, 180, 240, RED), (450, 200, 520, 245, BLUE)])
    script = [[RawDet("car", 0.9, 100, 200, 180, 240), RawDet("car", 0.2, 450, 200, 520, 245),     # low confidence: dropped
               RawDet("person", 0.9, 300, 100, 320, 160), RawDet("truck", 0.7, 450, 200, 520, 245)]]
    ob = OnboardPerception(ListBackend(script), min_conf=0.25)
    out = ob.process(img)
    ds = out["dets"]
    assert [(d.label, d.colour, d.side, d.track_id, d.age) for d in ds] == [("car", "red", "left", 1, 1), ("truck", "blue", "right", 2, 1)]
    out = ob.process(img)
    assert [d.age for d in out["dets"]] == [2, 2] and set(out["latency_ms"]) == {"detect", "colour", "track", "total"}
    st = ob.stats()
    assert st["frames"] == 2 and st["frames_with_vehicle"] == 2 and st["tracks"] == 2 and st["latency_ms"]["total"]["median"] >= 0


def test_to_blobs_keeps_only_the_wanted_object_and_colour_with_blob_like_area():
    img = scene([(100, 200, 180, 240, RED), (450, 200, 520, 245, BLUE)])
    ob = OnboardPerception(ListBackend([[RawDet("car", 0.9, 90, 190, 190, 250), RawDet("car", 0.9, 450, 200, 520, 245)]]))
    ds = ob.process(img)["dets"]
    b = to_blobs(ds, "red")
    assert len(b) == 1 and b[0]["label"] == "car" and b[0]["side"] == "left" and b[0]["track_id"] == 1
    assert b[0]["area"] == 80 * 40 and 0.15 < b[0]["cx"] < 0.25 and b[0]["w"] == 100
    assert [x["colour"] for x in to_blobs(ds, "blue")] == ["blue"] and to_blobs(ds, "green") == []
    assert to_blobs(ds, "red", obj="bus") == []                                 # a bus is not satisfied by a car detection


def test_a_red_object_that_is_not_a_vehicle_never_becomes_a_blob():
    img = scene([(300, 100, 340, 130, RED)])
    ob = OnboardPerception(ListBackend([[RawDet("fire hydrant", 0.9, 300, 100, 340, 130)]]))
    assert ob.process(img)["dets"] == [] and red_blobs(img)                    # the colour blob would have fired; the onboard AI does not


def test_blob_area_matches_the_red_blob_recogniser_not_the_total_red_pixels():
    """A car whose red body is split by a dark windscreen band: the blob recogniser reports the largest piece; the executor's
    thresholds are calibrated on that, so the onboard blob must report the same number (not the total of both pieces)."""
    img = scene([(300, 200, 360, 215, RED), (300, 219, 360, 245, RED)])            # two red pieces, a 4 px gap between them
    ref = red_blobs(img)
    assert len(ref) == 2 and ref[0]["area"] == 60 * 26
    ob = OnboardPerception(ListBackend(lambda bgr: [RawDet("car", 0.9, 295, 195, 365, 250)]))
    d = ob.process(img)["dets"][0]
    assert d.colour_px["red"] == 60 * 15 + 60 * 26 and d.red_blob_px == ref[0]["area"]
    b = to_blobs([d], "red")[0]
    assert b["area"] == ref[0]["area"]
