"""Tests for the app orchestrator, CaseResult, and PW3 folder structure."""

import numpy as np
import pandas as pd
import pytest

from Source import config
from Source.app.orchestrator import IDSSOrchestrator
from Source.app.use_cases import USE_CASES
from Source.data.preprocessing import INPUT_FIELDS, Preprocessor
from Source.explain.pipeline import RiskPipeline
from Source.explain.similar import SimilarCaseFinder
from Source.explain.unusual import DETECTOR_FILE, load_detector

pytestmark = pytest.mark.skipif(
    not (config.PREPROCESSING_FILE.exists() and DETECTOR_FILE.exists()),
    reason="run `python -m Source.data.build_dataset` and `python -m Source.explain.unusual`",
)


class FixedProbModel:
    def __init__(self, prob: float):
        self.prob = prob

    def predict_default_proba(self, readable: pd.DataFrame, scaled: pd.DataFrame) -> np.ndarray:
        return np.full(len(readable), self.prob, dtype=float)


@pytest.fixture(scope="module")
def shared_components():
    prep = Preprocessor.load()
    finder = SimilarCaseFinder.from_training_data()
    detector = load_detector(finder)
    return prep, finder, detector


@pytest.fixture(scope="module")
def production_orchestrator(shared_components) -> IDSSOrchestrator:
    prep, finder, detector = shared_components
    return IDSSOrchestrator(preprocessor=prep, similar_finder=finder, unusual_detector=detector)


def make_orchestrator(shared_components, probs: tuple[float, float, float]) -> IDSSOrchestrator:
    prep, finder, detector = shared_components
    models = {
        "logreg": FixedProbModel(probs[0]),
        "xgboost": FixedProbModel(probs[1]),
        "tree": FixedProbModel(probs[2]),
    }
    return IDSSOrchestrator(
        preprocessor=prep,
        pipeline=RiskPipeline(prep, models),
        similar_finder=finder,
        unusual_detector=detector,
    )


def test_pw3_deliverable_structure() -> None:
    root = config.ROOT
    for folder in ("Documentation", "Models", "Source", "Demo", "Presentation"):
        assert (root / folder).is_dir()
    assert (root / "README.txt").is_file()
    assert (config.MODELS_DIR / "logistic_regression_weights.json").is_file()
    assert (config.MODELS_DIR / "xgboost_feature_importance.json").is_file()


def test_use_cases_schema() -> None:
    for uc in USE_CASES.values():
        assert set(INPUT_FIELDS).issubset(uc.inputs.keys())
        assert uc.expected_outcome in ("approve", "review", "reject")


def test_case_result_fields(shared_components) -> None:
    orch = make_orchestrator(shared_components, (0.02, 0.03, 0.04))
    res = orch.evaluate_applicant(USE_CASES["uc1_prime_approval"].inputs, risk_cutoff=0.12)

    assert res.combined_probability == pytest.approx(0.03)
    assert res.model_disagreement == pytest.approx(0.02)
    assert len(res.similar_cases.neighbours) == 5
    assert "approve_below" in res.policy_summary
    assert res.to_dict()["decision"] == "approve"


def test_decision_thresholds(shared_components) -> None:
    inputs = USE_CASES["uc1_prime_approval"].inputs

    low_orch = make_orchestrator(shared_components, (0.02, 0.03, 0.04))
    assert low_orch.evaluate_applicant(inputs, risk_cutoff=0.12, review_margin=0.03).decision == "approve"

    mid_orch = make_orchestrator(shared_components, (0.11, 0.12, 0.13))
    assert mid_orch.evaluate_applicant(inputs, risk_cutoff=0.12, review_margin=0.03).decision == "review"

    high_orch = make_orchestrator(shared_components, (0.25, 0.30, 0.35))
    assert high_orch.evaluate_applicant(inputs, risk_cutoff=0.12, review_margin=0.03).decision == "reject"


def test_unusual_profile_goes_to_review(shared_components) -> None:
    orch = make_orchestrator(shared_components, (0.02, 0.02, 0.02))
    res = orch.evaluate_applicant(USE_CASES["uc4_unusual_ood_review"].inputs, risk_cutoff=0.25)
    assert res.is_unusual is True
    assert res.decision == "review"


def test_end_to_end_use_cases(production_orchestrator: IDSSOrchestrator) -> None:
    for uc in USE_CASES.values():
        res = production_orchestrator.evaluate_applicant(uc.inputs, risk_cutoff=uc.default_cutoff, review_margin=0.03)
        assert res.decision == uc.expected_outcome
        assert len(res.key_factors) == 5
        assert res.officer_summary and res.customer_letter


def _recommendation(at) -> str:
    texts = [m.value for m in at.markdown if "Recommendation: " in m.value]
    assert texts, "the live recommendation panel is missing"
    return texts[0].split('aria-label="Recommendation: ', 1)[1].split('"', 1)[0]


def test_streamlit_app_live_recommendation() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(config.ROOT / "Source" / "app" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # No example-case picker any more; the form starts from a neutral, low-risk profile
    assert not at.selectbox
    assert at.slider(key="risk_cutoff_pct").max == 30.0  # range used in the report (5% to 30%)
    assert _recommendation(at) == "Approve"

    # Editing the form changes the recommendation in place and announces the change
    at.number_input(key="late90").set_value(4).run()
    assert not at.exception
    assert _recommendation(at) == "Reject"
    assert any("Changed from Approve" in m.value for m in at.markdown)
    assert any("Recommendation changed" in t.value for t in at.toast)

    # The customer letter is clearly a draft that is never sent automatically
    assert any("not sent automatically" in m.value for m in at.markdown)

    # Reset brings the neutral profile back
    at.button(key="reset_form").click().run()
    assert not at.exception
    assert at.number_input(key="late90").value == 0
    assert _recommendation(at) == "Approve"

    # A bank rule can override a low score: the risk bar must then follow the final
    # recommendation (highlighted Review zone) and say that a rule overrode the score
    at.number_input(key="monthly_debt").set_value(1400.0).run()
    at.number_input(key="monthly_income").set_value(1250.0).run()
    assert not at.exception
    assert _recommendation(at) == "Manual review"
    panel = next(m.value for m in at.markdown if "Recommendation: " in m.value)
    assert "final-review" in panel and 'class="z review active"' in panel
    assert "Rule override" in panel
    at.button(key="reset_form").click().run()

    # Toggling missing-value checkboxes and the policy sliders must never crash
    at.slider(key="risk_cutoff_pct").set_value(6.0).run()
    assert not at.exception
    at.slider(key="risk_cutoff_pct").set_value(30.0).run()
    assert not at.exception
    for key in ("income_declared", "dependents_declared"):
        at.checkbox(key=key).uncheck().run()
        assert not at.exception
        at.checkbox(key=key).check().run()
        assert not at.exception
