"""The command line: exit codes and the files it promises."""

from __future__ import annotations

from wound_bandage.cli import main


def test_place_writes_a_comparison(synthetic_path, tmp_path):
    code = main(
        [
            "place",
            "--image",
            str(synthetic_path),
            "--out",
            str(tmp_path),
            "--label",
            "arm",
            "--detector",
            "color",
        ]
    )
    assert code == 0
    assert (tmp_path / "arm" / "compare.png").exists()
    assert (tmp_path / "arm" / "metrics.json").exists()


def test_missing_image_exits_two_with_a_message(tmp_path, capsys):
    code = main(["place", "--image", str(tmp_path / "nope.jpg"), "--out", str(tmp_path)])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_synthetic_command_writes_an_image_and_a_mask(tmp_path):
    target = tmp_path / "arm.png"
    assert main(["synthetic", "--out", str(target)]) == 0
    assert target.exists()
    assert (tmp_path / "arm_mask.png").exists()
