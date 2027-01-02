import faiss
import numpy as np
import pytest

from venn import OutcomeService
from venn.adapters import FaissOutcomeAdapter
from venn.heads.outcome import BilinearHead, advantage_weights, chunk_split, fit_outcome_head, memory_policy, records_from_store
from venn.profiles import VectorTag

TAG = VectorTag("experimental:family-test", "0" * 40, "test-8", 8, ("image",))
OPTIONS = ["left", "right", "fire"]


def toy_store(rng, cases=600):
    """Three clusters; the best option differs per cluster, with some stored cases taking the wrong option."""
    centres = rng.normal(size=(3, 8)).astype(np.float32)
    partitions = {option: {"index": faiss.IndexFlatL2(8), "ids": [], "outcomes": [], "exact_positions": {}} for option in OPTIONS}
    truth = {}
    for i in range(cases):
        cluster = i % 3
        vector = (centres[cluster] + .15 * rng.normal(size=8)).astype(np.float16).astype(np.float32)
        option = OPTIONS[cluster] if rng.random() < .7 else OPTIONS[rng.integers(3)]
        outcome = 1. if option == OPTIONS[cluster] else -1.
        part = partitions[option]
        key = np.asarray(vector, np.float16).tobytes()
        import hashlib
        part["exact_positions"][hashlib.sha256(key).digest()] = len(part["ids"])
        part["ids"].append(i)
        part["outcomes"].append(outcome)
        part["index"].add(vector[None])
        truth[i] = cluster
    return FaissOutcomeAdapter(partitions, tag=TAG, query_dtype="float16"), centres


def test_chunk_split_shares_and_records_need_export():
    split = chunk_split(6400, seed=3)
    counts = np.bincount(split, minlength=3) / 6400
    assert abs(counts[0] - .6) < .05 and abs(counts[1] - .2) < .05 and abs(counts[2] - .2) < .05
    assert all(len(set(split[i:i + 64])) == 1 for i in range(0, 6400, 64))

    class NoExport:
        tag = TAG

        def search(self, *args, **kwargs):
            return {}

    with pytest.raises(ValueError, match="export"):
        records_from_store(NoExport(), OPTIONS)


def test_memory_policy_matches_the_api_answer():
    rng = np.random.default_rng(0)
    adapter, centres = toy_store(rng)
    service = OutcomeService(head_device="cpu")
    handle = service.register_store(adapter)
    queries = np.concatenate([centres, rng.normal(size=(5, 8))]).astype(np.float16)
    greedy, utilities, baseline = memory_policy(adapter, queries, OPTIONS, k=5, exact_match=True, unsupported_value=0.)
    states = [{"vector": q.astype(np.float32), "tag": TAG.to_dict()} for q in queries]
    question = {"q": {"type": "nearest_outcome", "store": handle, "options": OPTIONS, "k": 5, "exact_match": True, "unsupported_value": 0.}}
    api = service.decide_batch(states, question, rng=np.random.default_rng(0))
    for row, result in enumerate(api["results"]):
        answer = result["answers"]["q"]
        assert OPTIONS[greedy[row]] == answer["answer"]
        np.testing.assert_allclose(utilities[row], [answer["options"][o]["mean"] for o in OPTIONS], rtol=1e-5)
    assert np.isfinite(baseline).all()


def test_minimizing_awr_weights_favor_lower_costs_and_reach_registration(monkeypatch):
    rewards = np.array([-1., 1.])
    maximize, tau = advantage_weights(rewards, np.zeros(2), np.ones(2, bool))
    minimize, cost_tau = advantage_weights(rewards, np.zeros(2), np.ones(2, bool), goal="minimize")
    assert maximize[1] > maximize[0] and minimize[0] > minimize[1]
    np.testing.assert_array_equal(maximize, minimize[::-1])
    assert tau == cost_tau

    from venn.heads import outcome

    adapter, _ = toy_store(np.random.default_rng(1))
    service = OutcomeService(head_device="cpu")
    store = service.register_store(adapter)
    real_weights = outcome.advantage_weights
    calls = []

    def weights(*args, **kwargs):
        calls.append(kwargs["goal"])
        return real_weights(*args, **kwargs)

    monkeypatch.setattr(outcome, "advantage_weights", weights)
    service.register_family("cost", from_store=store, options=OPTIONS, objective="awr",
                            goal="minimize", fit={"max_epochs": 1})
    assert calls == ["minimize"]


@pytest.mark.parametrize("scale", [1e-200, 1e200, 1e308])
def test_advantage_weights_preserve_scale_for_extreme_finite_values(scale):
    outcomes = np.array([-scale, scale])
    for goal, sign in [("maximize", 1), ("minimize", -1)]:
        weights, tau = advantage_weights(outcomes, -outcomes, np.ones(2, bool), goal=goal)
        assert tau == scale
        np.testing.assert_allclose(weights, np.exp(np.array([-2., 2.]) * sign), rtol=1e-6)
    _, tau = advantage_weights(np.full(2, scale), np.zeros(2), np.ones(2, bool))
    assert tau == 1.


@pytest.mark.parametrize("offset", [1e16, 1e200, -1e16, -1e200])
def test_advantage_weights_preserve_spread_for_adjacent_large_offsets(offset):
    adjacent = np.nextafter(offset, 0.)
    outcomes = np.array([adjacent, offset])
    weights, tau = advantage_weights(outcomes, outcomes[::-1], np.ones(2, bool))
    assert tau == pytest.approx(abs(offset - adjacent) / 2)
    expected = np.exp(np.array([-2., 2.]) * np.sign(offset - adjacent))
    np.testing.assert_allclose(weights, expected, rtol=1e-6)


def test_advantage_weights_reject_overflow_on_float32_conversion():
    with pytest.raises(ValueError, match="float32"):
        advantage_weights([1., 1.], [-100., 0.], np.ones(2, bool), clip=1e100)


def test_numerical_validation_in_temperature_ece_and_advantage_weights():
    from venn.heads.calibration import fit_temperature
    from venn.heads.family import debiased_ece, ece_interval

    # fit_temperature accepts -inf masks on non-target entries and rejects NaN, +inf, or out-of-range targets.
    masked = np.array([[2., -1., -np.inf], [-1., 2., -np.inf], [1., 0., -np.inf], [0., 1., -np.inf]])
    targets = np.array([0, 1, 1, 0])
    assert fit_temperature(masked, targets) == pytest.approx(fit_temperature(masked[:, :2], targets), rel=1e-6)
    with pytest.raises(ValueError, match="nonempty"):
        fit_temperature(np.zeros((0, 2)), np.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="finite"):
        fit_temperature(np.array([[np.nan, 0.]]), np.array([0]))
    with pytest.raises(ValueError, match="finite"):
        fit_temperature(np.array([[np.inf, 0.]]), np.array([0]))
    with pytest.raises(ValueError, match="target logits"):
        fit_temperature(np.array([[-np.inf, 0.]]), np.array([0]))
    with pytest.raises(ValueError, match="class indices"):
        fit_temperature(np.array([[1., 0.]]), np.array([2]))

    # debiased_ece / ece_interval reject empty inputs and misaligned groups.
    with pytest.raises(ValueError, match="nonempty"):
        debiased_ece(np.zeros((0, 2)), np.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="bins"):
        debiased_ece(np.array([[0.8, 0.2]]), np.array([0]), bins=0)
    with pytest.raises(ValueError, match="groups"):
        ece_interval(np.array([[0.8, 0.2], [0.3, 0.7]]), np.array([0, 1]), groups=["only-one"])

    # advantage_weights rejects non-finite inputs, invalid clip, and empty train masks; handles extreme spread.
    with pytest.raises(ValueError, match="finite"):
        advantage_weights(np.array([np.nan, 1.]), np.zeros(2), np.ones(2, bool))
    with pytest.raises(ValueError, match="clip"):
        advantage_weights(np.array([0., 1.]), np.zeros(2), np.ones(2, bool), clip=0.)
    with pytest.raises(ValueError, match="train_mask"):
        advantage_weights(np.array([0., 1.]), np.zeros(2), np.zeros(2, bool))
    w, tau = advantage_weights(np.array([0., 1e200]), np.zeros(2), np.ones(2, bool), clip=20.)
    assert np.isfinite(w).all() and np.isfinite(tau) and tau > 0


def test_small_option_chunks_still_have_all_fitting_slices():
    class Export:
        def export(self):
            return {str(i): (np.random.default_rng(i).normal(size=(80, 8)), np.ones(80))
                    for i in range(4)}

    records = records_from_store(Export(), [str(i) for i in range(4)], seed=0)
    assert len(records["x"]) == 320
    assert set(records["split"]) == {0, 1, 2}
    for start in range(0, 320, 80):
        assert len(set(records["split"][start:start + 64])) == 1
        assert len(set(records["split"][start + 64:start + 80])) == 1
    head, report = fit_outcome_head(records, records["action"], np.eye(4), rank=2, max_epochs=2)
    assert all(report["records"][name] > 0 for name in ("train", "early_stop", "report"))
    assert report["early_stop_history"][0] > 0
    assert np.isfinite(report["losses"]["early_stop"])
    for split, epochs in ((np.zeros(320), 1), (records["split"], 0)):
        with pytest.raises(ValueError, match="nonempty"):
            fit_outcome_head({**records, "split": split}, records["action"], np.eye(4), max_epochs=epochs)


@pytest.mark.parametrize("objective", ["bc", "awr"])
def test_register_family_answers_without_a_lookup_and_round_trips(tmp_path, objective):
    rng = np.random.default_rng(1)
    adapter, centres = toy_store(rng)
    service = OutcomeService(head_device="cpu")
    handle = service.register_store(adapter)
    summary = service.register_family("policy", from_store=handle, options=OPTIONS, objective=objective, k=5,
                                      exact_match=True, unsupported_value=0., seed=0, fit={"max_epochs": 40, "batch": 128, "lr": 1e-2})
    assert summary["parameters"] == 8 * 16 + 3 * 16 + 1 and summary["cases"] == 600 and summary["objective"] == objective
    report = summary["report"]
    assert report["records"]["train"] + report["records"]["early_stop"] + report["records"]["report"] == 600
    assert report["labels"]["objective"] == objective and (report["labels"]["tau"] is None) == (objective == "bc")
    # The head recovers the cluster structure: at the cluster centres it prefers the cluster's option.
    states = [{"vector": c, "tag": TAG.to_dict()} for c in centres]
    answers = service.decide_batch(states, {"move": {"type": "nearest_outcome", "family": "policy"}}, rng=np.random.default_rng(0))
    picks = [r["answers"]["move"]["answer"] for r in answers["results"]]
    assert picks == OPTIONS
    first = answers["results"][0]["answers"]["move"]
    assert first["options"] is None and first["family"] == "policy" and first["objective"] == objective
    assert len(first["head"]) == 3 and first["exploratory"] is False and first["goal"] == "maximize"
    assert adapter.export()["left"][0].shape[1] == 8  # the store is untouched
    # Exploration still applies and is flagged.
    explored = service.decide_batch(states, {"move": {"type": "nearest_outcome", "family": "policy"}},
                                    rng=np.random.default_rng(0), epsilon=[1., 1., 1.])
    assert all(r["answers"]["move"]["exploratory"] for r in explored["results"])
    # Save, load into a fresh service, identical scores.
    path = tmp_path / "policy.pt"
    sha = service.save_family("policy", path)
    fresh = OutcomeService(head_device="cpu")
    assert fresh.load_family("policy", path) == sha == summary["sha256"]
    np.testing.assert_allclose(fresh.head_values("policy", centres), service.head_values("policy", centres), rtol=1e-6)
    assert fresh.families["policy"]["memory_question"] == {"k": 5, "exact_match": True, "unsupported_value": 0.}
    # Warm start continues from the registered weights.
    again = service.register_family("policy2", from_store=handle, options=OPTIONS, objective=objective, k=5, exact_match=True,
                                    unsupported_value=0., warm_start="policy", fit={"max_epochs": 1, "batch": 128})
    assert again["report"]["warm_start"] is True


@pytest.mark.parametrize("objective", ["bc", "awr"])
def test_muon_family_registration_serving_and_round_trip(tmp_path, monkeypatch, objective):
    adapter, centres = toy_store(np.random.default_rng(31))
    service = OutcomeService(head_device="cpu")
    store = service.register_store(adapter)
    summary = service.register_family(
        "muon-policy", from_store=store, options=OPTIONS, objective=objective, rank=2,
        fit={"optimizer": "muon", "muon_lr": .01, "lr": .001, "max_epochs": 2, "batch": 128},
    )
    assert summary["report"]["hyperparameters"]["optimizer"] == "muon"
    scores = service.head_values("muon-policy", centres)
    assert np.isfinite(scores).all()

    def no_lookup(*args, **kwargs):
        pytest.fail("A compiled family must serve without a store lookup")

    monkeypatch.setattr(adapter, "search", no_lookup)
    states = [{"vector": vector, "tag": TAG.to_dict()} for vector in centres]
    response = service.decide_batch(
        states, {"q": {"type": "nearest_outcome", "family": "muon-policy"}},
    )
    assert all(result["answers"]["q"]["family"] == "muon-policy"
               for result in response["results"])

    path = tmp_path / "muon-policy.pt"
    sha = service.save_family("muon-policy", path)
    fresh = OutcomeService(head_device="cpu")
    assert fresh.load_family("muon-policy", path) == sha
    np.testing.assert_array_equal(fresh.head_values("muon-policy", centres), scores)
    assert fresh.families["muon-policy"]["report"] == summary["report"]


def test_family_validation_fails_closed():
    rng = np.random.default_rng(2)
    adapter, centres = toy_store(rng)
    service = OutcomeService(head_device="cpu")
    handle = service.register_store(adapter)
    with pytest.raises(ValueError, match="Unknown app-owned outcome store"):
        service.register_family("p", from_store="missing", options=OPTIONS)
    with pytest.raises(ValueError, match="Invalid family"):
        service.register_family("p", from_store=handle, options=OPTIONS, objective="huber")
    with pytest.raises(ValueError, match="option vector"):
        service.register_family("p", from_store=handle, options=OPTIONS, option_vectors=np.ones((2, 4)))
    with pytest.raises(ValueError, match="warm_start"):
        service.register_family("p", from_store=handle, options=OPTIONS, warm_start="nothing")
    states = [{"vector": centres[0], "tag": TAG.to_dict()}]
    with pytest.raises(ValueError, match="Unknown registered family"):
        service.decide_batch(states, {"q": {"type": "nearest_outcome", "family": "p"}})
    service.register_family("p", from_store=handle, options=OPTIONS, fit={"max_epochs": 1, "batch": 128})
    with pytest.raises(ValueError, match="options must match"):
        service.decide_batch(states, {"q": {"type": "nearest_outcome", "family": "p", "options": ["left", "right"]}})
    with pytest.raises(ValueError, match="goal"):
        service.decide_batch(states, {"q": {"type": "nearest_outcome", "family": "p", "goal": "minimize"}})
    other = VectorTag("experimental:family-test", "1" * 40, "test-8", 8, ("image",))
    with pytest.raises(ValueError, match="mismatch"):
        service.decide_batch([{"vector": centres[0], "tag": other.to_dict()}], {"q": {"type": "nearest_outcome", "family": "p"}})
    small = {o: {"index": faiss.IndexFlatL2(8), "ids": [], "outcomes": [], "exact_positions": {}} for o in OPTIONS}
    tiny = service.register_store(FaissOutcomeAdapter(small, tag=TAG, query_dtype="float16"))
    with pytest.raises(ValueError, match="at least"):
        service.register_family("tiny", from_store=tiny, options=OPTIONS)


def test_registration_owns_option_vectors_and_report(tmp_path):
    adapter, centres = toy_store(np.random.default_rng(1))
    service = OutcomeService(head_device="cpu")
    vectors = np.eye(len(OPTIONS), dtype=np.float32)
    summary = service.register_family("policy", from_store=service.register_store(adapter), options=OPTIONS,
                                      option_vectors=vectors, fit={"max_epochs": 1})
    scores = service.head_values("policy", centres).copy()
    vectors[:] = 0
    summary["report"]["labels"]["objective"] = "edited"
    np.testing.assert_array_equal(service.head_values("policy", centres), scores)

    service.save_family("policy", tmp_path / "policy.pt")
    fresh = OutcomeService(head_device="cpu")
    fresh.load_family("policy", tmp_path / "policy.pt")
    np.testing.assert_array_equal(fresh.head_values("policy", centres), scores)
    assert fresh.families["policy"]["report"]["labels"]["objective"] == "awr"


def test_export_isolation_warm_start_option_vectors_and_checkpoint_integrity(tmp_path):
    import torch
    from venn.heads.outcome import load_family

    # FaissOutcomeAdapter.export() must return copied arrays detached from internal storage.
    part = {"index": faiss.IndexFlatL2(2), "ids": [0], "outcomes": np.array([1.5], dtype=np.float32)}
    part["index"].add(np.array([[1., 0.]], dtype=np.float32))
    tag2 = VectorTag("experimental:export-test", "0" * 40, "test-2", 2, ("image",))
    adapter2 = FaissOutcomeAdapter({"a": part}, tag=tag2)
    vecs, outs = adapter2.export()["a"]
    outs[0] = 999.
    assert part["outcomes"][0] == pytest.approx(1.5)

    # warm_start must reject changed option_vectors even when the shape matches.
    adapter, _ = toy_store(np.random.default_rng(11))
    service = OutcomeService(head_device="cpu")
    store = service.register_store(adapter)
    opt_a = np.eye(len(OPTIONS), dtype=np.float32)
    opt_b = np.roll(opt_a, 1, axis=1)
    service.register_family("base", from_store=store, options=OPTIONS, option_vectors=opt_a, rank=2,
                            fit={"max_epochs": 1, "batch": 128})
    with pytest.raises(ValueError, match="warm_start"):
        service.register_family("changed", from_store=store, options=OPTIONS, option_vectors=opt_b, rank=2,
                                warm_start="base", fit={"max_epochs": 1, "batch": 128})

    # Tampered or non-finite outcome family checkpoints must be rejected on load.
    path = tmp_path / "base.pt"
    service.save_family("base", path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["state_dict"]["bias"] = payload["state_dict"]["bias"] + 1.0
    torch.save(payload, path)
    with pytest.raises(ValueError, match="checksum"):
        load_family(path)
    payload["state_dict"]["bias"] = torch.tensor(float("nan"))
    payload.pop("sha256", None)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="finite"):
        load_family(path)


@pytest.mark.parametrize("forced_action", [0, 1])
@pytest.mark.parametrize("preference,epsilon,probabilities", [
    ([3., 1.], .1, [.95, .05]),
    ([3., 3.], .1, [.5, .5]),
    ([3., 1.], 1., [.5, .5]),
    ([3., 1.], 0., [1., 0.]),
    ([3., 3.], 0., [.5, .5]),
])
def test_family_action_probability_includes_exploration_and_ties(monkeypatch, preference, epsilon, probabilities, forced_action):
    from types import SimpleNamespace

    service = OutcomeService(head_device="cpu")
    service.families["policy"] = {"options": ["a", "b"], "tag": TAG.to_dict(),
                                  "goal": "maximize", "objective": "bc"}
    monkeypatch.setattr(service, "head_values", lambda name, vectors: np.asarray([preference]))
    rng = SimpleNamespace(random=lambda: 0., integers=lambda n: forced_action,
                          choice=lambda candidates: candidates[min(forced_action, len(candidates) - 1)])
    states = [{"vector": np.ones(8), "tag": TAG.to_dict()}]
    questions = {"q": {"type": "nearest_outcome", "family": "policy"}}
    answer = service.decide_batch(states, questions, epsilon=[epsilon], rng=rng)["results"][0]["answers"]["q"]
    assert answer["action_probability"] == pytest.approx(probabilities[["a", "b"].index(answer["action"])])
    assert answer["probabilities"] is None and answer["confidence"] is None


def test_bilinear_head_state_dict_layout_is_stable():
    head = BilinearHead(2304, 768, 16)
    assert sum(p.numel() for p in head.parameters()) == 49153
    assert set(head.state_dict()) == {"left.weight", "right.weight", "bias"}
    assert sum(p.numel() for p in BilinearHead(2304, 3, 16).parameters()) == 36913
