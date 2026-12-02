"""classification/common.py：六種訓練方式共用的切分 / 門檻 / 決策邏輯（純 numpy/pandas/sklearn，不需模型）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

CLS_DIR = Path(__file__).resolve().parents[1] / "classification"
sys.path.insert(0, str(CLS_DIR))

C = pytest.importorskip("common")
pytest.importorskip("sklearn")


def test_out_paths_anchored_and_match_production():
    for p in C.OUT_PATHS.values():
        assert p.is_absolute()
    # 上線 guardrail 讀取的位置
    from app.services import guardrail  # noqa: F401  (torch 以 stub 取代時也可 import)
    assert C.OUT_PATHS["transformer_ovr"].resolve() == guardrail.MODEL_DIR.resolve()


def test_ovr_decide_matches_production_rule():
    th = {"NORMAL": 0.5, "ABUSIVE": 0.5, "PROMPT_ATTACK": 0.5, "SPAM": 0.5}
    probs = np.array([
        [0.9, 0.6, 0.1, 0.1],   # 兩個過門檻 → 取最高 NORMAL
        [0.2, 0.3, 0.1, 0.4],   # 都沒過 → UNCERTAIN（即使 SPAM 最高）
        [0.1, 0.2, 0.7, 0.8],   # SPAM
    ])
    assert list(C.ovr_decide(probs, th)) == ["NORMAL", "UNCERTAIN", "SPAM"]


def test_threshold_plateau_takes_median_not_minimum():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.01, 0.02, 0.98, 0.99])  # 0.05~0.95 全部 F1=1 → 舊版會取下限
    t = C.find_best_threshold(y, p, "X")
    assert 0.45 <= t <= 0.55


def test_split_is_deterministic_and_leak_free():
    df = C.load_dataset(verbose=False)
    a = C.split_dataset(df, verbose=False)
    b = C.split_dataset(df, verbose=False)
    assert list(a.X_test) == list(b.X_test)
    assert not ({C.norm_key(t) for t in a.X_train} & {C.norm_key(t) for t in a.X_test})
    assert set(a.y_test) == set(C.LABELS)


def test_hard_eval_not_in_training_data():
    X_hard, _ = C.load_hard_eval()
    df = C.load_dataset(verbose=False)
    assert X_hard is not None
    assert not ({C.norm_key(t) for t in X_hard} & set(df["key"]))


def test_blind_eval_not_in_training_data_or_hard_eval():
    sets = C.load_eval_sets()
    assert set(sets) == {"hard_eval", "blind_eval"}
    X_blind, y_blind = sets["blind_eval"]
    blind_keys = {C.norm_key(t) for t in X_blind}
    assert len(blind_keys) == len(X_blind) == 200
    assert set(y_blind) == set(C.LABELS)
    df = C.load_dataset(verbose=False)
    assert not (blind_keys & set(df["key"]))
    assert not (blind_keys & {C.norm_key(t) for t in sets["hard_eval"][0]})


def test_blind_eval_csv_matches_source():
    """blind_eval.csv 由 step09 從 curated_blind_eval.py 產生；改了來源要重跑 step09。"""
    import sys
    sys.path.insert(0, str(C.ROOT / "data_pipeline"))
    import curated_blind_eval

    X_blind, y_blind = C.load_eval_sets()["blind_eval"]
    assert list(zip(X_blind, y_blind)) == [(t, lb) for t, lb in curated_blind_eval.BLIND_EVAL]


def test_macro_f1_is_the_selection_metric():
    assert C.macro_f1([0, 1, 1, 0], [0, 1, 1, 0]) == 1.0
    assert abs(C.macro_f1(["A", "A", "B", "B"], ["A", "B", "B", "B"]) - (2 / 3 + 0.8) / 2) < 1e-9


def test_no_early_stopping_and_selection_by_val_macro_f1():
    """負責人決定（2026-12-02）：不早停、保留 checkpoint、用 val macro-F1 挑模型。"""
    root = C.ROOT
    hf = (root / "transformer" / "hf_lib.py").read_text(encoding="utf-8")
    assert 'metric_for_best_model="eval_macro_f1"' in hf and "greater_is_better=True" in hf
    for f in ["transformer/train_multiclass_transformer.py", "transformer/train_ovr_transformer.py",
              "BILSTM/train_multiclass_bilstm.py", "BILSTM/train_ovr_bilstm.py", "BILSTM/bilstm_lib.py"]:
        src = (root / f).read_text(encoding="utf-8")
        assert "EarlyStopping" not in src and "patience" not in src.lower(), f
    for f in ["transformer/train_multiclass_transformer.py", "transformer/train_ovr_transformer.py"]:
        assert "compute_metrics=H.compute_metrics" in (root / f).read_text(encoding="utf-8"), f


def test_hard_val_is_independent_of_training_and_eval_sets():
    """hard_val（2026-12-02）只用來挑 checkpoint / 選門檻：不得出現在訓練集、hard_eval、blind_eval。"""
    X_hv, y_hv = C.load_hard_eval(C.HARD_VAL_PATH)
    assert X_hv is not None and len(X_hv) >= 300
    hv_keys = {C.norm_key(t) for t in X_hv}
    assert len(hv_keys) == len(X_hv) and "" not in hv_keys
    assert set(y_hv) == set(C.LABELS)
    df = C.load_dataset(verbose=False)
    assert not (hv_keys & set(df["key"]))
    for name, (X_e, _) in C.load_eval_sets().items():
        assert not (hv_keys & {C.norm_key(t) for t in X_e}), name


def test_hard_val_csv_matches_source():
    """hard_val.csv 由 step09 從 curated_hard_val.py 產生；改了來源要重跑 step09。"""
    import sys
    sys.path.insert(0, str(C.ROOT / "data_pipeline"))
    import curated_hard_val

    X_hv, y_hv = C.load_hard_eval(C.HARD_VAL_PATH)
    assert list(zip(X_hv, y_hv)) == [(t, lb) for t, lb in curated_hard_val.HARD_VAL]


def test_selection_set_is_val_plus_hard_val():
    """挑 checkpoint / 選門檻用的 val 會併入 hard_val；train / test 不受影響。"""
    df = C.load_dataset(verbose=False)
    with_hv = C.split_dataset(df, verbose=False)
    plain = C.split_dataset(df, verbose=False, with_hard_val=False)
    X_hv, _ = C.load_hard_eval(C.HARD_VAL_PATH)
    assert list(with_hv.X_train) == list(plain.X_train) and list(with_hv.X_test) == list(plain.X_test)
    assert list(with_hv.X_val) == list(plain.X_val) + list(X_hv)
    assert len(with_hv.y_val) == len(with_hv.X_val)
