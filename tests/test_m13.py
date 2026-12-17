import json, sys, tempfile, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import make_scenarios as ms, full_metrics as fm
from vlnav import enav_nlm

H = {"name": "H1", "instruction": "Take off and turn left onto the road. Follow it for about 24 metres, then turn right. Follow it for about 100 metres. A red car is on your left. Stop next to it. Keep clear of obstacles on the way.",
     "eval_goal": {"n": 1, "e": 2, "radius_m": 8}}

def test_distance_perturbation_seeded_and_gt_untouched():
    a, b = ms.make(H, "d30", 1), ms.make(H, "d30", 1)
    assert a["instruction"] == b["instruction"] != H["instruction"]
    assert a["eval_goal"] == H["eval_goal"]

def test_open_last_leg():
    t = ms.make(H, "open", 1)["instruction"]
    assert "100 metres" not in t and "24 metres" in t and "until you reach" in t

def test_paraphrase_changes_text():
    assert ms.make(H, "para", 1)["instruction"] != " ".join(H["instruction"].split())

def test_metrics():
    fl = [{"mode": "x", "exists": True, "final": 4, "closest": 4, "verified": True, "failure": None, "flown": 120, "ref": 100},
          {"mode": "x", "exists": True, "final": 15, "closest": 6, "verified": True, "failure": None, "flown": 100, "ref": 100},
          {"mode": "x", "exists": True, "final": 50, "closest": 50, "verified": False, "failure": "search_exhausted", "flown": 90, "ref": 100},
          {"mode": "x", "exists": False, "final": None, "closest": None, "verified": False, "failure": "search_exhausted", "flown": 90, "ref": None}]
    t = fm.table(fl)
    assert t["SR@8"] == "1/3" and t["SR@20"] == "2/3" and t["OSR@8"] == "2/3" and t["CR"] == "1/1"
    assert t["NE_all"] == 23.0 and t["stopped_wrong"] == 1

def test_nlm_robust():
    ans = lambda p: '{"landmarks":["car"],"attributes":{"car":["red"]},"safety":["avoid"]}' if "navigation language" in p else "garbage"
    n = enav_nlm.parse("x", ans)
    assert n["landmarks"] == ["car"] and enav_nlm.target_prompt(n) == "a photo of a red car" and n["raw_ok"] == 1
