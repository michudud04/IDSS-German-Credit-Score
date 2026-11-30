"""Streamlit web interface for the Credit Decision Support System.

Run from the repository root:
    PYTHONPATH=. streamlit run Source/app/app.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Source import config
from Source.app.case_result import CaseResult
from Source.app.orchestrator import IDSSOrchestrator
from Source.app.use_cases import USE_CASES
from Source.data.preprocessing import Preprocessor
from Source.explain.features import FIELDS, format_value
from Source.explain.similar import SimilarCaseFinder
from Source.explain.unusual import load_detector
from Source.app.style import DECISION_STYLES, anchor, block_title, card_title, inject_css, render_nav, section_head

st.set_page_config(
    page_title="Credit Decision Support",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading models and training data...")
def get_orchestrator() -> IDSSOrchestrator:
    """Load preprocessing, models, and nearest-neighbour index once at startup."""
    prep = Preprocessor.load()
    finder = SimilarCaseFinder.from_training_data()
    detector = load_detector(finder)
    return IDSSOrchestrator(preprocessor=prep, similar_finder=finder, unusual_detector=detector)


@st.cache_data(show_spinner=False)
def get_test_cases_table() -> pd.DataFrame:
    """Run the 4 pre-defined test cases once at their default settings."""
    orchestrator = get_orchestrator()
    rows = []
    for uc_obj in USE_CASES.values():
        uc_res = orchestrator.evaluate_applicant(
            uc_obj.inputs,
            risk_cutoff=uc_obj.default_cutoff,
            review_margin=0.03,
        )
        rows.append({
            "Case": uc_obj.title,
            "Expected": uc_obj.expected_outcome,
            "Decision": uc_res.decision,
            "Combined risk": f"{uc_res.combined_probability:.1%}",
            "LogReg / XGBoost / Tree": (
                f"{uc_res.probabilities['logreg']:.1%} / "
                f"{uc_res.probabilities['xgboost']:.1%} / "
                f"{uc_res.probabilities['tree']:.1%}"
            ),
            "50-neighbour default rate": f"{uc_res.similar_cases.neighbourhood_default_rate:.1%}",
            "Unusual": "Yes" if uc_res.is_unusual else "No",
        })
    return pd.DataFrame(rows)


def _load_preset_into_state(preset_key: str) -> None:
    """Populate all applicant widgets from the selected example case."""
    if preset_key == "custom":
        return
    uc = USE_CASES[preset_key]
    inp = uc.inputs
    st.session_state["risk_cutoff_pct"] = float(uc.default_cutoff * 100)
    st.session_state["review_margin_pct"] = 3.0
    st.session_state["rev_util_pct"] = float(inp["RevUtil"] * 100.0)
    st.session_state["income_declared"] = inp["MonthlyIncome"] is not None
    st.session_state["monthly_income"] = float(inp["MonthlyIncome"] if inp["MonthlyIncome"] is not None else 4500.0)
    st.session_state["monthly_debt"] = float(inp["MonthlyDebt"])
    st.session_state["open_lines"] = int(inp["OpenLines"])
    st.session_state["real_estate"] = int(inp["RealEstateLines"])
    st.session_state["late30"] = int(inp["Late30_59"])
    st.session_state["late60"] = int(inp["Late60_89"])
    st.session_state["late90"] = int(inp["Late90"])
    st.session_state["late_code_flag"] = bool(inp["LateCodeFlag"])
    st.session_state["age"] = int(inp["Age"])
    st.session_state["dependents_declared"] = inp["Dependents"] is not None
    st.session_state["dependents"] = int(inp["Dependents"] if inp["Dependents"] is not None else 0)




def render_decision_box(result: CaseResult) -> None:
    """Display the recommendation as a dark hero tile with the policy figures and reasons."""
    style = DECISION_STYLES[result.decision]
    reasons_html = "".join(f"<li>{r}</li>" for r in result.decision_reasons)
    pol = result.policy_summary

    st.markdown(
        f"""
        <section class="idss-decision" aria-label="Recommendation: {style['label']}">
            <div class="eyebrow"><span class="dot" style="background:{style['color']}"></span>Recommendation</div>
            <div class="headline">{style['headline']}</div>
            <div class="risk">Combined default risk <strong>{result.combined_probability:.1%}</strong></div>
            <div class="idss-stats">
                <div><div class="v">{pol['approve_below']:.1%}</div><div class="l">Approve below</div></div>
                <div><div class="v">{result.risk_cutoff:.1%}</div><div class="l">Risk cut-off</div></div>
                <div><div class="v">{pol['reject_from']:.1%}</div><div class="l">Reject from</div></div>
                <div><div class="v">{result.model_disagreement:.1%}</div><div class="l">Model spread</div></div>
            </div>
            <ul class="idss-reasons">{reasons_html}</ul>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_unusual_box(result: CaseResult) -> None:
    """Warning card shown inside the decision tile when the applicant differs strongly from training data."""
    trigger_labels = {
        "far_from_past_applicants": "Far from past applicants",
        "extreme_value": "Extreme value",
        "outside_observed_range": "Outside observed range",
        "lateness_code": "Unexplained lateness code (96/98)",
    }
    triggers_text = ", ".join(trigger_labels.get(t, t) for t in result.unusual.triggers)
    reasons = "".join(f"<li>{r}</li>" for r in result.unusual.reasons)
    st.markdown(
        f"""
        <div class="idss-unusual">
            <div class="t">Unusual applicant profile</div>
            <p>Triggers: {triggers_text}</p>
            <ul>{reasons}</ul>
            <p>Distance score: {result.unusual.score:.2f} (threshold: {result.unusual.threshold:.2f}).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_models_tab(orchestrator: IDSSOrchestrator) -> None:
    """Show ensemble weights and global feature weights/importances."""
    block_title("Ensemble weights", first=True)
    weights = orchestrator.pipeline.weights
    w_df = pd.DataFrame([
        {"Model": "XGBoost Classifier", "Feature space": "Readable units", "Weight": f"{weights['xgboost']:.0%}"},
        {"Model": "Logistic Regression", "Feature space": "Log-transformed & standardised", "Weight": f"{weights['logreg']:.0%}"},
        {"Model": "Decision Tree Classifier", "Feature space": "Readable units", "Weight": f"{weights['tree']:.0%}"},
    ])
    st.dataframe(w_df, width="stretch", hide_index=True)

    lr_data = json.loads((config.MODELS_DIR / "logistic_regression_weights.json").read_text())
    xgb_data = json.loads((config.MODELS_DIR / "xgboost_feature_importance.json").read_text())

    col_lr, col_xgb = st.columns(2)
    with col_lr:
        block_title("Logistic regression weights")
        st.dataframe(pd.DataFrame(lr_data["coefficients"]), width="stretch", hide_index=True)

    with col_xgb:
        block_title("XGBoost feature importances")
        st.dataframe(pd.DataFrame(xgb_data["feature_importances"]), width="stretch", hide_index=True)


def render_applicant_form() -> tuple[dict, float, float]:
    """Applicant configurator: decision settings plus three input cards, laid out in the main page."""
    with st.container(key="card_settings"):
        card_title("Decision settings", "How strict the bank wants to be for this file.")
        s1, s2 = st.columns(2, gap="large")
        risk_cutoff = (
            s1.slider(
                "Risk cut-off (%)",
                min_value=5.0,
                max_value=35.0,
                step=0.5,
                key="risk_cutoff_pct",
            )
            / 100.0
        )
        review_margin = (
            s2.slider(
                "Review margin (+/- %)",
                min_value=1.0,
                max_value=8.0,
                step=0.5,
                key="review_margin_pct",
            )
            / 100.0
        )

    st.markdown('<div style="height:20px"></div>', unsafe_allow_html=True)
    col_fin, col_hist, col_pers = st.columns(3, gap="medium")

    with col_fin, st.container(key="card_financial"):
        card_title("Financial profile", "Income, debt and credit lines.")
        rev_util_pct = st.number_input(
            "Revolving credit utilisation (%)",
            min_value=0.0,
            max_value=500.0,
            step=5.0,
            key="rev_util_pct",
        )
        income_declared = st.checkbox("Monthly income declared", key="income_declared")
        if income_declared:
            st.session_state.setdefault("monthly_income", 4500.0)
            monthly_income = st.number_input(
                "Monthly income ($)",
                min_value=0.0,
                max_value=1_000_000.0,
                step=250.0,
                key="monthly_income",
            )
        else:
            monthly_income = np.nan
        monthly_debt = st.number_input(
            "Monthly debt payments ($)",
            min_value=0.0,
            max_value=100_000.0,
            step=100.0,
            key="monthly_debt",
        )
        open_lines = st.number_input(
            "Open credit lines and loans",
            min_value=0,
            max_value=60,
            step=1,
            key="open_lines",
        )
        real_estate = st.number_input(
            "Real-estate loans",
            min_value=0,
            max_value=30,
            step=1,
            key="real_estate",
        )

    with col_hist, st.container(key="card_history"):
        card_title("Payment history", "Late payments over the last 2 years.")
        late30 = st.number_input("Payments 30-59 days late", min_value=0, max_value=30, step=1, key="late30")
        late60 = st.number_input("Payments 60-89 days late", min_value=0, max_value=30, step=1, key="late60")
        late90 = st.number_input("Payments 90+ days late", min_value=0, max_value=30, step=1, key="late90")
        late_code_flag = st.checkbox("Unexplained lateness code in records (96/98)", key="late_code_flag")

    with col_pers, st.container(key="card_personal"):
        card_title("Personal details", "Age and household.")
        age = st.number_input("Age (years)", min_value=18, max_value=105, step=1, key="age")
        dependents_declared = st.checkbox("Dependents declared", key="dependents_declared")
        if dependents_declared:
            st.session_state.setdefault("dependents", 0)
            dependents = float(
                st.number_input(
                    "Number of dependents",
                    min_value=0,
                    max_value=20,
                    step=1,
                    key="dependents",
                )
            )
        else:
            dependents = np.nan

    applicant_inputs = {
        "RevUtil": rev_util_pct / 100.0,
        "Age": float(age),
        "Late30_59": float(late30),
        "Late60_89": float(late60),
        "Late90": float(late90),
        "MonthlyIncome": monthly_income,
        "MonthlyDebt": float(monthly_debt),
        "OpenLines": float(open_lines),
        "RealEstateLines": float(real_estate),
        "Dependents": dependents,
        "LateCodeFlag": 1.0 if late_code_flag else 0.0,
    }
    return applicant_inputs, risk_cutoff, review_margin


def render_officer_tab(result: CaseResult) -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Combined risk", f"{result.combined_probability:.1%}")
    c2.metric("Logistic regression", f"{result.probabilities['logreg']:.1%}")
    c3.metric("XGBoost", f"{result.probabilities['xgboost']:.1%}")
    c4.metric("Decision tree", f"{result.probabilities['tree']:.1%}")
    c5.metric("50-neighbour default rate", f"{result.similar_cases.neighbourhood_default_rate:.1%}")

    block_title("Officer summary")
    st.markdown(f'<div class="idss-panel"><p>{result.officer_summary}</p></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        block_title("Main factors")
        factor_rows = []
        for kf in result.key_factors:
            factor_rows.append({
                "Field": kf.label,
                "Value": kf.value_text,
                "Effect on risk": f"{kf.contribution * 100:+.1f} pts",
                "LogReg": f"{kf.per_model['logreg'] * 100:+.1f} pts",
                "XGBoost": f"{kf.per_model['xgboost'] * 100:+.1f} pts",
                "Tree": f"{kf.per_model['tree'] * 100:+.1f} pts",
                "Type": "Sensitive" if kf.sensitive else ("Actionable" if kf.actionable else "History"),
            })
        st.dataframe(pd.DataFrame(factor_rows), width="stretch", hide_index=True)

    with col_right:
        block_title("Derived figures")
        prep = result.prepared_readable
        ratios_df = pd.DataFrame([
            {"Measure": "Debt-to-income ratio", "Value": f"{prep['DebtRatio']:.0%}"},
            {"Measure": "Monthly saving capacity", "Value": f"${prep['SavingCapacity']:,.0f}"},
            {"Measure": "Income per household member", "Value": f"${prep['IncomePerPerson']:,.0f}"},
            {
                "Measure": "Monthly income used",
                "Value": format_value("MonthlyIncome", prep["MonthlyIncome"], estimated=prep["IncomeMissing"] == 1),
            },
            {"Measure": "Total late payments (2 years)", "Value": f"{int(prep['LateTotal'])}"},
        ])
        st.dataframe(ratios_df, width="stretch", hide_index=True)

    block_title("Similar past applicants")
    st.markdown(
        f'<p class="idss-caption">Default rate among the {result.similar_cases.neighbourhood_size} most similar '
        f"past applicants: {result.similar_cases.neighbourhood_default_rate:.1%} "
        f"(overall training base rate: {result.similar_cases.base_rate:.1%}).</p>",
        unsafe_allow_html=True,
    )
    sim_rows = []
    for sc in result.similar_cases.neighbours:
        row_dict = {
            "Case ID": sc.case_id,
            "Distance": f"{sc.distance:.2f}",
            "Outcome": "Defaulted" if sc.defaulted else "No default",
        }
        for f_name in (
            "RevUtil", "MonthlyIncome", "MonthlyDebt", "Late30_59",
            "Late60_89", "Late90", "OpenLines", "RealEstateLines", "Age", "Dependents"
        ):
            est = f_name == "MonthlyIncome" and sc.income_estimated
            row_dict[FIELDS[f_name].label] = format_value(f_name, sc.inputs[f_name], estimated=est)
        sim_rows.append(row_dict)
    st.dataframe(pd.DataFrame(sim_rows), width="stretch", hide_index=True)


def render_customer_tab(result: CaseResult) -> None:
    col_letter, col_advice = st.columns([1.1, 1.0], gap="large")

    with col_letter:
        block_title("Customer letter", first=True)
        st.markdown(
            f'<div class="idss-letter">{result.customer_letter.replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )

    with col_advice:
        block_title("What would need to change", first=True)
        if result.decision == "approve":
            st.info("The application is below the automatic-approval limit. No changes needed.")
        elif result.advice:
            for idx, item in enumerate(result.advice, start=1):
                passes = item.passes_cutoff
                status = "Passes approval limit" if passes else "Lowers risk"
                steps = "; ".join(c.description for c in item.changes)
                st.markdown(
                    f"""
                    <div class="idss-option">
                        <div class="h"><span class="n">Option {idx}</span>
                            <span class="tag{' pass' if passes else ''}">{status}</span></div>
                        <div class="r">New risk <strong>{item.new_prob:.1%}</strong> · {item.prob_change * 100:+.1f} pts</div>
                        <div class="s">{steps}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        elif result.combined_probability < result.policy_summary["approve_below"]:
            st.info(
                "The estimated default risk is already below the approval limit; "
                "this file is under review for a non-risk reason (such as an unusual profile or affordability check)."
            )
        else:
            st.markdown(
                '<div class="idss-panel"><p>No single or dual adjustment to current debt, utilisation, or income '
                "is sufficient to reach the approval threshold.</p></div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    inject_css()
    orchestrator = get_orchestrator()

    # Initialise widget state on first page load
    if "selected_preset" not in st.session_state:
        st.session_state["selected_preset"] = "uc1_prime_approval"
        _load_preset_into_state("uc1_prime_approval")

    render_nav()

    # Tile 1 (parchment): title and example-case picker
    with st.container(key="intro_tile"):
        st.markdown(
            '<p class="idss-eyebrow">Retail credit scoring</p>'
            '<h1 class="idss-hero-title">Credit decisions, explained.</h1>'
            '<p class="idss-lead">Enter an applicant, set how strict the bank should be, '
            "and get a recommendation with the reasons behind it.</p>",
            unsafe_allow_html=True,
        )
        preset_keys = ["custom"] + list(USE_CASES.keys())
        preset_names = {
            "custom": "Custom input",
            **{k: v.title for k, v in USE_CASES.items()},
        }
        with st.container(key="preset_picker"):
            selected_preset = st.selectbox(
                "Example case",
                options=preset_keys,
                key="selected_preset",
                format_func=lambda k: preset_names[k],
                on_change=lambda: _load_preset_into_state(st.session_state["selected_preset"]),
                label_visibility="collapsed",
            )
        subtitle = USE_CASES[selected_preset].subtitle if selected_preset != "custom" else "Adjust any field below."
        st.markdown(f'<p class="idss-caption" style="margin-top:12px">{subtitle}</p>', unsafe_allow_html=True)

    # Tile 2 (dark): recommendation; filled once the inputs below are read
    decision_tile = st.container(key="decision_tile")

    # Tile 3 (white): applicant configurator
    with st.container(key="config_tile"):
        anchor("applicant")
        section_head("Applicant details.", "Every change updates the recommendation instantly.")
        applicant_inputs, risk_cutoff, review_margin = render_applicant_form()

    result = orchestrator.evaluate_applicant(
        applicant_inputs,
        risk_cutoff=risk_cutoff,
        review_margin=review_margin,
    )

    with decision_tile:
        anchor("decision")
        render_decision_box(result)
        if result.is_unusual:
            render_unusual_box(result)

    # Tile 4 (parchment): explanations, segmented control
    with st.container(key="results_tile"):
        anchor("explanations")
        section_head("Behind the decision.", "For the officer, for the customer, and for the models.")
        tab_officer, tab_customer, tab_cases, tab_models = st.tabs([
            "Officer view",
            "Customer view",
            "Test cases",
            "Models",
        ])
        with tab_officer:
            render_officer_tab(result)
        with tab_customer:
            render_customer_tab(result)
        with tab_cases:
            block_title("Summary of test cases", first=True)
            st.dataframe(get_test_cases_table(), width="stretch", hide_index=True)
        with tab_models:
            render_models_tab(orchestrator)

    with st.container(key="footer_tile"):
        st.markdown(
            '<div class="idss-footer">Intelligent Decision Support Systems · Practical Work 3. '
            "Recommendations support, and never replace, the credit officer's judgement. "
            "Trained on the “Give Me Some Credit” dataset.</div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
