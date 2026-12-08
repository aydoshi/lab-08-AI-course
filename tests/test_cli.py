import json

import pytest

from shoplearn.cli import main


def run_main(args, capsys):
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def train_args(tmp_path, days, out, seed=0, extra=()):
    return ["train", "--fee", "100", "--days", str(days), "--seed", str(seed),
            "--out", str(tmp_path / out), *extra]


def assert_clean_failure(code, err, out_path):
    assert code != 0
    assert err.strip()
    assert "Traceback" not in err
    assert not out_path.exists()


def test_resume_gives_identical_file(tmp_path):
    assert main(train_args(tmp_path, 1000, "a.ckpt")) == 0
    assert main(train_args(tmp_path, 400, "b.ckpt")) == 0
    resume = ["--resume", str(tmp_path / "b.ckpt")]
    assert main(train_args(tmp_path, 600, "c.ckpt", extra=resume)) == 0
    assert (tmp_path / "a.ckpt").read_bytes() == (tmp_path / "c.ckpt").read_bytes()


def test_same_command_same_file(tmp_path):
    main(train_args(tmp_path, 500, "x.ckpt"))
    main(train_args(tmp_path, 500, "y.ckpt"))
    assert (tmp_path / "x.ckpt").read_bytes() == (tmp_path / "y.ckpt").read_bytes()


def test_evaluate_prints_one_json_object(tmp_path, capsys):
    main(train_args(tmp_path, 500, "a.ckpt"))
    capsys.readouterr()
    code, out, err = run_main(["evaluate", str(tmp_path / "a.ckpt")], capsys)
    assert code == 0
    result = json.loads(out)
    assert result["days_trained"] == 500
    assert result["fee"] == 100
    assert result["seed"] == 0
    assert len(result["policy"]) == 11
    assert len(result["q_sha256"]) == 64
    assert result["regret"] == pytest.approx(result["optimum"] - result["score"])


def test_missing_checkpoint(tmp_path, capsys):
    resume = ["--resume", str(tmp_path / "nothing.ckpt")]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=resume), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


def test_truncated_checkpoint(tmp_path, capsys):
    main(train_args(tmp_path, 300, "a.ckpt"))
    capsys.readouterr()
    text = (tmp_path / "a.ckpt").read_text(encoding="utf-8")
    (tmp_path / "cut.ckpt").write_text(text[: len(text) // 2], encoding="utf-8")
    resume = ["--resume", str(tmp_path / "cut.ckpt")]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=resume), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")
    code, _, err = run_main(["evaluate", str(tmp_path / "cut.ckpt")], capsys)
    assert code != 0
    assert "Traceback" not in err


def test_resume_with_other_seed(tmp_path, capsys):
    main(train_args(tmp_path, 300, "a.ckpt", seed=0))
    capsys.readouterr()
    resume = ["--resume", str(tmp_path / "a.ckpt")]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", seed=1, extra=resume), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


def test_resume_with_other_epsilon(tmp_path, capsys):
    main(train_args(tmp_path, 300, "a.ckpt"))
    capsys.readouterr()
    extra = ["--resume", str(tmp_path / "a.ckpt"), "--epsilon", "0.3"]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=extra), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


@pytest.mark.parametrize("extra", [["--alpha", "2"], ["--epsilon", "1.5"], ["--half-life", "0"],
                                   ["--fee", "-1"], ["--seed", "-1"]])
def test_argument_out_of_range(tmp_path, capsys, extra):
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=extra), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


def test_days_zero(tmp_path, capsys):
    code, _, err = run_main(train_args(tmp_path, 0, "out.ckpt"), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


def test_missing_argument():
    with pytest.raises(SystemExit) as info:
        main(["train", "--days", "10"])
    assert info.value.code != 0


def test_compare_output(capsys):
    code, out, err = run_main(["compare", "--fee", "100", "--days", "300", "--n-seeds", "2"],
                              capsys)
    assert code == 0
    result = json.loads(out)
    assert result["fee"] == 100
    assert result["days"] == 300
    assert result["n_seeds"] == 2
    assert len(result["routes"]) == 3
    assert {"route", "runs", "regret_mean", "score_sd"} <= set(result["routes"][0])


def test_compare_needs_two_seeds(capsys):
    code, _, err = run_main(["compare", "--fee", "100", "--days", "300", "--n-seeds", "1"], capsys)
    assert code != 0
    assert "Traceback" not in err


def damaged_copy(tmp_path, name, change):
    data = json.loads((tmp_path / "a.ckpt").read_text(encoding="utf-8"))
    change(data)
    (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")


def test_unknown_format_version(tmp_path, capsys):
    main(train_args(tmp_path, 300, "a.ckpt"))
    capsys.readouterr()
    damaged_copy(tmp_path, "v.ckpt", lambda d: d.update(format_version=99))
    resume = ["--resume", str(tmp_path / "v.ckpt")]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=resume), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")


def test_checkpoint_without_q_table(tmp_path, capsys):
    main(train_args(tmp_path, 300, "a.ckpt"))
    capsys.readouterr()
    damaged_copy(tmp_path, "m.ckpt", lambda d: d.pop("q"))
    resume = ["--resume", str(tmp_path / "m.ckpt")]
    code, _, err = run_main(train_args(tmp_path, 10, "out.ckpt", extra=resume), capsys)
    assert_clean_failure(code, err, tmp_path / "out.ckpt")