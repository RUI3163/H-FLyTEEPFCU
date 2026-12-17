import json, os, sys
import cv2, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import t_scan_sheet as ts  # noqa: E402


def test_sheet_shape_and_green_border_only_inside_range():
    frames = [np.full((48, 64, 3), 100, np.uint8) for _ in range(5)]
    s = ts.tile_sheet(frames, [0, 15, 30, 45, 60], [(30, 60)], cols=3, tile_w=64)
    assert s.shape == (96, 192, 3)
    inside, outside = s[48 + 30, 3], s[30, 3]                            # tile 3 (row 1, col 0) is 45 deg, tile 0 is 0 deg
    assert tuple(inside) == (0, 200, 0) and tuple(outside) != (0, 200, 0)


def test_main_writes_the_sheet(tmp_path):
    from vlnav.frameio import save_frame
    (tmp_path / "frames").mkdir()
    idx = []
    for i in range(8):
        save_frame(str(tmp_path / "frames"), f"f{i}", np.full((48, 64, 3), 90, np.uint8), None)
        idx.append({"stem": f"f{i}", "yaw_deg": (200 + 15 * i) % 360})
    (tmp_path / "index.jsonl").write_text("\n".join(json.dumps(x) for x in idx))
    assert ts.main(["--run-dir", str(tmp_path), "--junction-yaw", "30", "75"]) == 0
    assert (tmp_path / "scan_sheet.jpg").exists()
