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
