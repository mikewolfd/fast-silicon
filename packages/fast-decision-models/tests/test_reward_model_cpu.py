from dataclasses import replace

import pytest

from fast_decision_models import RewardModelScorer
from fast_decision_models import reward_model as reward


def test_reward_scores_candidates_independently_and_keeps_abstention_causes(monkeypatch):
    profile = reward.load_reward_profile()
    calls = []
    scores = {"clear": 5.0, "middle": 1.5, "same": 1.5, "low": 0.0}

    def load(scorer):
        def score(prompt, candidate):
            calls.append((prompt, candidate))
            return scores[candidate], len(candidate)

        scorer._score_one = score
        scorer._fingerprint = profile.fingerprint

    monkeypatch.setattr(RewardModelScorer, "_load", load)
    with RewardModelScorer() as scorer:
        first, second, tie, margin = scorer.score_best_of_k([
            ("query", ["low", "clear"]), ("query", ["clear", "low"]),
            ("query", ["same", "middle"]), ("query", ["low", "middle"]),
        ])
        assert first.scores == tuple(reversed(second.scores))
        assert (first.verdict, second.verdict) == (1, 0)
        assert first.token_counts == (3, 5)
        assert first.decision_margin == 5.0
        assert sum(first.probs) == pytest.approx(1.0)
        assert (tie.verdict, tie.abstain_reason) == ("uncertain", "noise_band")
        assert (margin.verdict, margin.abstain_reason) == ("uncertain", "confidence_margin")
        assert calls == [("query", name) for name in ("low", "clear", "clear", "low", "same", "middle", "low", "middle")]
        assert scorer.score_best_of_k([]) == []
        with pytest.raises(ValueError, match="2 to 8"):
            scorer.score_best_of_k([("query", ["low"])])


def test_reward_setup_mismatch_keeps_scores_and_explains_recovery(monkeypatch):
    expected = reward.load_reward_profile().fingerprint
    assert expected["chip_family"] == "M5"
    assert expected["mlx_version"] == "0.32.5"

    def load(scorer):
        scorer._score_one = lambda _prompt, answer: (float(answer), 1)
        scorer._fingerprint = {**expected, "chip_family": "M4"}

    monkeypatch.setattr(RewardModelScorer, "_load", load)
    scorer = RewardModelScorer()
    result, = scorer.score_best_of_k([{"prompt": "q", "candidates": ["0", "3"]}])
    assert result.scores == (0.0, 3.0)
    assert result.abstain and result.abstain_reason == "chip family M4 not verified"
    assert result.setup_action
    scorer.profile = replace(scorer.profile, on_mismatch="answer")
    result, = scorer.score_best_of_k([("q", ["0", "3"])])
    assert result.verdict == 1


def test_reward_cache_uses_model_revision_checksums_and_offline_mode(tmp_path, monkeypatch):
    from fast_shared.outcome_eval import hub_loader

    calls = []

    def download(key, name, **kwargs):
        info = kwargs["lock"]["datasets"][key]
        assert info["repo_id"] == reward.MODEL_ID
        assert info["license"] == "Apache-2.0"
        assert len(info["revision"]) == 40
        assert len(info["pinned_files"][name]["sha256"]) == 64
        assert kwargs["repo_type"] == "model"
        assert kwargs["local_files_only"] is True
        calls.append(name)

    monkeypatch.setattr(hub_loader, "download_pinned_file", download)
    root = reward.resolve_reward_model(cache_dir=tmp_path, local_files_only=True)
    assert root.parent == tmp_path
    assert len(calls) == 9 and "model.safetensors" in calls


def test_exact_reward_fixture_does_not_make_an_unlisted_build_ready():
    from fast_decision_models import _determinism_cases as fixture
    from fast_decision_models._determinism import ScoreObservation, compare_observations

    profile = reward.load_reward_profile()
    setup = {**profile.fingerprint, "macos_build": "unverified-build"}
    observations = [ScoreObservation(tuple(scores), setup, (32, 32)) for scores in fixture.REWARD_SCORES]
    result = compare_observations(profile, [case["id"] for case in fixture.REWARD_CASES],
                                  observations, observations, fixture.REWARD_SCORES, preference=True)

    assert result["digest_matches"] and result["score_bits_identical"]
    assert not result["passed"]
    assert all(row["verdict"] == "uncertain" for row in result["items"])


@pytest.mark.parametrize("explicit", [False, True])
def test_reward_load_verifies_each_checkpoint_file_once(tmp_path, monkeypatch, explicit):
    from hashlib import sha256

    from fast_shared.outcome_eval import hub_loader

    profile = reward.load_reward_profile()
    model = tmp_path / "checkpoint"
    model.mkdir()
    files = {name: (len(data), sha256(data).hexdigest()) for name, data in
             (("model.safetensors", b"synthetic weights"), ("chat_template.jinja", b"synthetic template"))}
    for name in files:
        (model / name).touch()
    calls = []

    def checksum(file):
        calls.append(file.name)
        return files[file.name][1]

    def stage(*, cache_dir, local_files_only):
        assert cache_dir == tmp_path and local_files_only
        for name in files:
            checksum(model / name)
        return model

    monkeypatch.setattr(reward, "_FILES", files)
    monkeypatch.setattr(hub_loader, "compute_file_sha256", checksum)
    monkeypatch.setattr(reward, "resolve_reward_model", stage)
    monkeypatch.setattr(reward, "find_spec", lambda _name: object())
    monkeypatch.setattr(reward, "version", lambda _name: "test")
    monkeypatch.setattr(reward, "runtime_fingerprint", lambda **settings: settings)
    monkeypatch.setattr(reward, "_load_pointwise", lambda _directory: (lambda *_args: (1.0, 1), "template", "float32"))

    with RewardModelScorer(model_dir=model if explicit else None, cache_dir=tmp_path,
                           local_files_only=True, profile=profile) as scorer:
        assert scorer._load() == model
        scorer.score_best_of_k([("query", ["one", "two"])])
    assert calls == list(files)


def test_read_safetensors_tensor_selective_bf16_and_f32_cpu(tmp_path) -> None:
    import json
    import struct

    import numpy as np

    w_big = np.arange(16, dtype="<f4").tobytes()
    f32_head = np.array([[1.25, -0.5, 0.75, 2.0]], dtype="<f4")
    bf16_vals = np.array([[1.5, -2.25]], dtype="<f4")
    bf16_u16 = (bf16_vals.view(np.uint32) >> 16).astype("<u2")
    raw_blob = w_big + f32_head.tobytes() + bf16_u16.tobytes()
    header = {
        "big.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(w_big)]},
        "score.weight": {"dtype": "F32", "shape": [1, 4], "data_offsets": [len(w_big), len(w_big) + 16]},
        "bf16.weight": {"dtype": "BF16", "shape": [1, 2], "data_offsets": [len(w_big) + 16, len(raw_blob)]},
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    st_path = tmp_path / "model.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + raw_blob)

    got_f32 = reward._read_safetensors_tensor(st_path, "score.weight")
    got_bf16 = reward._read_safetensors_tensor(st_path, "bf16.weight")
    np.testing.assert_allclose(got_f32, f32_head)
    np.testing.assert_allclose(got_bf16, bf16_vals, atol=1e-2)
    with pytest.raises(KeyError):
        reward._read_safetensors_tensor(st_path, "missing")


def test_reward_truncation_preserves_candidate_tail_and_prefix_cache_isolation_cpu(monkeypatch, caplog) -> None:
    import logging
    import sys
    from types import ModuleType, SimpleNamespace

    import numpy as np

    class _Tok:
        def encode(self, text, add_special_tokens=False):
            return [int(tok) for tok in text.split()]

        def decode(self, ids, skip_special_tokens=False):
            return " ".join(str(x) for x in ids)

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            p = self.encode(messages[0]["content"])
            c = self.encode(messages[1]["content"])
            return [9001] + p + [9002] + c + [9003]

    tok = _Tok()
    # Long prompt (50 tokens) + intact short candidate (4 tokens) under max_tokens=24: candidate stays 100% intact.
    long_prompt = " ".join(str(i) for i in range(100, 150))
    cand_short = "1 2 3 999"
    out = reward._truncate_conversation_ids(tok, long_prompt, cand_short, max_tokens=24)
    assert len(out) <= 24
    assert [1, 2, 3, 999, 9003] == out[-5:]

    # Overlong candidate (40 tokens) keeps both head and final conclusion token (777).
    long_cand = " ".join(str(i) for i in range(738, 778))
    out_c = reward._truncate_conversation_ids(tok, "10 11 12", long_cand, max_tokens=24)
    assert len(out_c) <= 24 and 777 in out_c

    # Verify _score_candidates_with_prefix_cache prefills shared prefix once & isolates per-candidate cache.
    class _FakeArray:
        def __init__(self, data):
            self.arr = np.asarray(data)
            self.dtype = self.arr.dtype

        def __array__(self, dtype=None):
            return self.arr if dtype is None else self.arr.astype(dtype)

        def astype(self, dt):
            return _FakeArray(self.arr.astype(dt))

        def __getitem__(self, key):
            return _FakeArray(self.arr[key])

        def item(self):
            return float(self.arr.reshape(-1)[0])

        @property
        def T(self):
            return _FakeArray(self.arr.T)

    fake_mx = ModuleType("mlx.core")
    fake_mx.int32 = np.int32  # type: ignore[attr-defined]
    fake_mx.float32 = np.float32  # type: ignore[attr-defined]
    fake_mx.array = lambda data, dtype=None: _FakeArray(np.asarray(data, dtype=dtype))  # type: ignore[attr-defined]
    fake_mx.matmul = lambda a, b: _FakeArray(a.arr @ b.arr)  # type: ignore[attr-defined]
    fake_mx.eval = lambda *_a: None  # type: ignore[attr-defined]
    cleared = []
    fake_mx.clear_cache = lambda: cleared.append(True)  # type: ignore[attr-defined]

    class _Cache:
        def __init__(self):
            self.state = [_FakeArray([0.0])]

    forward_lens: list[int] = []

    def _backbone(ids_mx, cache=None):
        seq = ids_mx.arr[0].tolist()
        forward_lens.append(len(seq))
        base = float(cache[0].state[0].arr[0]) if cache is not None else 0.0
        val = base + sum(float(x) for x in seq)
        if cache is not None:
            cache[0].state[0] = _FakeArray([val])
        return _FakeArray([[[val]]])

    head = _FakeArray([[1.0]])
    prefix = list(range(20))
    seqs = [prefix + [100], prefix + [200]]
    res = reward._score_candidates_with_prefix_cache(
        seqs, lambda s: (float(sum(s)), len(s)), lambda _m: [_Cache()], _backbone, head, fake_mx,
    )
    assert forward_lens == [20, 1, 1]
    assert res == [(float(sum(prefix) + 100), 21), (float(sum(prefix) + 200), 21)]

    # Verify load_reward_profile has refit_command & warns when effective lead width < 0.15, plus close() cache clear.
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    prof = reward.load_reward_profile()
    assert prof.refit_command == "decision-models refit --backend reward-model --fit-file FIT.jsonl --output PROFILE.json"
    narrow = replace(prof, confidence_margin=0.0)
    with caplog.at_level(logging.WARNING, logger="fast_decision_models.reward_model"):
        sc = RewardModelScorer(profile=narrow, backbone_dtype="float32", reuse_prompt_cache=True)
    assert any("0.15 BF16-vs-FP32" in rec.getMessage() for rec in caplog.records)
    sc.close()
    assert cleared == [True]

    # Verify compare_observations measures pairwise lead delta rather than constant raw offset on preference.
    from fast_decision_models._determinism import ScoreObservation, compare_observations

    p_clean = replace(prof, fingerprint=None, verified_on=None, behaviour_digest=None, lead_noise_band=0.05)
    ids = [f"id-{i}" for i in range(32)]
    base_vecs = [(2.0, 0.0) for _ in range(32)]
    shifted = [ScoreObservation((3.0, 1.0), None, (10, 10)) for _ in range(32)]
    assert compare_observations(p_clean, ids, shifted, shifted, base_vecs, preference=True)["passed"] is True
    opposite = [ScoreObservation((1.9, 0.2), None, (10, 10)) for _ in range(32)]
    rep_opp = compare_observations(p_clean, ids, opposite, opposite, base_vecs, preference=True)
    assert not rep_opp["passed"] and any("lead difference" in f for f in rep_opp["failures"])
