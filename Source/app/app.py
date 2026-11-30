"""Streamlit web interface for the Credit Decision Support System.

Run from the repository root:
    PYTHONPATH=. streamlit run Source/app/app.py

Layout (top to bottom):
    1. Intro tile: what the tool does and the 4 steps to use it.
    2. Workspace: applicant form on the left, live recommendation on the right.
       The recommendation panel stays in view while scrolling the form and
       flags every change of decision.
    3. Explanations: officer view, customer letter (draft, never sent
       automatically) and the models behind the score.
"""

import json
import sys
from html import escape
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
from Source.app.style import (
    DECISION_STYLES,
    anchor,
    block_title,
    card_title,
    explainer,
    inject_css,
    render_nav,
    section_head,
)
from Source.data.preprocessing import Preprocessor
from Source.explain.features import FIELDS, format_value
from Source.explain.similar import SimilarCaseFinder
from Source.explain.unusual import load_detector

st.set_page_config(
    page_title="Credit Decision Support",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Neutral starting profile (an average, low-risk file) so the page is never empty.
# The officer overwrites these values with the real applicant.
DEFAULT_STATE = {
    "risk_cutoff_pct": 12.0,
    "review_margin_pct": 3.0,
    "rev_util_pct": 30.0,
    "income_declared": True,
    "monthly_income": 5000.0,
    "monthly_debt": 1500.0,
    "open_lines": 8,
    "real_estate": 1,
    "late30": 0,
    "late60": 0,
    "late90": 0,
    "late_code_flag": False,
    "age": 45,
    "dependents_declared": True,
    "dependents": 0,
}

DECISION_MEANING = {
    "approve": "The estimated risk is below the automatic-approval limit. The loan can be granted.",
    "review": "The file falls in the grey zone or needs a human check. A credit officer should look at it before deciding.",
    "reject": "The estimated risk is above the rejection limit, or a bank rule applies. The loan should not be granted as it stands.",
}


@st.cache_resource(show_spinner="Loading models and training data...")
def get_orchestrator() -> IDSSOrchestrator:
    """Load preprocessing, models, and nearest-neighbour index once at startup."""
    prep = Preprocessor.load()
    finder = SimilarCaseFinder.from_training_data()
    detector = load_detector(finder)
    return IDSSOrchestrator(preprocessor=prep, similar_finder=finder, unusual_detector=detector)


def _reset_form() -> None:
    """Put every applicant field back to the neutral starting profile."""
    for key, value in DEFAULT_STATE.items():
        st.session_state[key] = value


def _track_change(result: CaseResult) -> dict | None:
    """Compare with the previous run so the UI can show what just changed."""
    prev = st.session_state.get("_last_result")
    st.session_state["_last_result"] = {"decision": result.decision, "prob": result.combined_probability}
    if prev is None:
        return None
    delta = result.combined_probability - prev["prob"]
    if prev["decision"] == result.decision and abs(delta) < 0.0005:
        return None
    return {"from": prev["decision"], "delta": delta, "decision_changed": prev["decision"] != result.decision}


# ---------------------------------------------------------------------------
# Live recommendation panel (right column, sticky)
# ---------------------------------------------------------------------------

def _one_line(html: str) -> str:
    """Strip indentation so Markdown never mistakes nested HTML for a code block."""
    return "".join(line.strip() for line in html.splitlines())


def _score_only_decision(result: CaseResult) -> str:
    """What the risk score alone would recommend, before bank rules are applied."""
    pol = result.policy_summary
    if result.combined_probability < pol["approve_below"]:
        return "approve"
    if result.combined_probability >= pol["reject_from"]:
        return "reject"
    return "review"


def _risk_scale_html(result: CaseResult) -> str:
    """Horizontal bar: green / orange / red zones with the applicant's marker.

    The zone of the final recommendation is highlighted and the others dimmed, so the
    bar always agrees with the headline. The marker stays at the true estimated risk;
    when a bank rule overrides the score, a line says so explicitly.
    """
    pol = result.policy_summary
    approve_below, reject_from = pol["approve_below"], pol["reject_from"]
    scale_max = max(0.40, reject_from * 1.6, result.combined_probability * 1.1)

    def pct(x: float) -> float:
        return max(0.0, min(100.0, x / scale_max * 100))

    final = result.decision
    by_score = _score_only_decision(result)

    def active(zone: str) -> str:
        return " active" if zone == final else ""

    override = ""
    if by_score != final:
        override = (
            f'<div class="override"><span class="pill {final}">Rule override</span>'
            f"The score alone would say <b>{DECISION_STYLES[by_score]['label']}</b>, "
            f"but a bank rule moves this file to <b>{DECISION_STYLES[final]['label']}</b>. See the first reason below.</div>"
        )

    marker = pct(result.combined_probability)
    return f"""
        <div class="idss-scale final-{final}" role="img" aria-label="Risk {result.combined_probability:.1%}; final recommendation {DECISION_STYLES[final]['label']}; approve below {approve_below:.1%}, reject from {reject_from:.1%}">
            <div class="track">
                <span class="z approve{active('approve')}" style="width:{pct(approve_below):.2f}%"></span>
                <span class="z review{active('review')}" style="left:{pct(approve_below):.2f}%;width:{pct(reject_from) - pct(approve_below):.2f}%"></span>
                <span class="z reject{active('reject')}" style="left:{pct(reject_from):.2f}%;right:0"></span>
                <span class="marker {final}" style="left:{marker:.2f}%"></span>
            </div>
            <div class="legend">
                <span class="{active('approve').strip()}"><i class="approve"></i>Approve &lt; {approve_below:.1%}</span>
                <span class="{active('review').strip()}"><i class="review"></i>Officer review</span>
                <span class="{active('reject').strip()}"><i class="reject"></i>Reject &ge; {reject_from:.1%}</span>
            </div>
            {override}
        </div>
    """


def render_decision_panel(result: CaseResult, change: dict | None) -> None:
    """Compact dark card with the recommendation, a risk scale and the main reasons."""
    style = DECISION_STYLES[result.decision]
    changed_cls = " changed" if change and change["decision_changed"] else (" updated" if change else "")

    if change and change["decision_changed"]:
        badge = f'<span class="badge strong">Changed from {DECISION_STYLES[change["from"]]["label"]}</span>'
    elif change:
        badge = f'<span class="badge">Risk {change["delta"] * 100:+.1f} pts &middot; same decision</span>'
    else:
        badge = '<span class="badge muted">Updates as you edit</span>'

    reasons = "".join(f"<li>{escape(r)}</li>" for r in result.decision_reasons[:3])
    unusual = ""
    if result.is_unusual:
        unusual = (
            '<div class="idss-unusual-mini"><strong>Unusual profile.</strong> '
            "This applicant is unlike past applicants, so the model estimate is less reliable. "
            "See the officer view for details.</div>"
        )

    st.markdown(
        _one_line(f"""
        <section class="idss-live{changed_cls}" aria-label="Recommendation: {style['label']}" aria-live="polite">
            <div class="top">
                <span class="eyebrow"><span class="dot" style="background:{style['color']}"></span>Live recommendation</span>
                {badge}
            </div>
            <div class="headline" style="--accent:{style['color']}">{style['headline']}</div>
            <div class="meaning">{DECISION_MEANING[result.decision]}</div>
            <div class="risk">Estimated default risk <strong>{result.combined_probability:.1%}</strong></div>
            {_risk_scale_html(result)}
            <div class="why">Why</div>
            <ul class="reasons">{reasons}</ul>
            {unusual}
            <a class="more" href="#explanations">Full explanation and customer letter &darr;</a>
        </section>
        """),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Applicant form (left column)
# ---------------------------------------------------------------------------

def render_applicant_form() -> tuple[dict, float, float]:
    """Applicant fields grouped in cards, with a short hint on every field."""
    with st.container(key="card_financial"):
        card_title("1 · Financial profile", "Income, debts and credit lines, as declared in the application.")
        rev_util_pct = st.number_input(
            "Revolving credit utilisation (%)",
            min_value=0.0, max_value=500.0, step=5.0, key="rev_util_pct",
            help="Share of available credit-card and credit-line limits currently used. Above 100% means over the limit.",
        )
        f1, f2 = st.columns(2)
        with f1:
            monthly_debt = st.number_input(
                "Monthly debt payments ($)",
                min_value=0.0, max_value=100_000.0, step=100.0, key="monthly_debt",
                help="All monthly repayments: loans, mortgage, alimony, minimum card payments.",
            )
        with f2:
            income_declared = st.checkbox(
                "Monthly income declared", key="income_declared",
                help="Untick when the applicant did not give an income. The system then estimates it and says so.",
            )
            if income_declared:
                st.session_state.setdefault("monthly_income", 5000.0)
                monthly_income = st.number_input(
                    "Monthly income ($)",
                    min_value=0.0, max_value=1_000_000.0, step=250.0, key="monthly_income",
                    help="Gross monthly income before tax.",
                )
            else:
                monthly_income = np.nan
                st.markdown('<p class="idss-hint">Income will be estimated from similar applicants.</p>',
                            unsafe_allow_html=True)
        f3, f4 = st.columns(2)
        open_lines = f3.number_input(
            "Open credit lines and loans", min_value=0, max_value=60, step=1, key="open_lines",
            help="Number of open loans and credit lines (cards, car loans, mortgages...).",
        )
        real_estate = f4.number_input(
            "Real-estate loans", min_value=0, max_value=30, step=1, key="real_estate",
            help="Mortgages and home-equity lines, included in the number above.",
        )

    with st.container(key="card_history"):
        card_title("2 · Payment history", "Late payments over the last 2 years, from the credit bureau.")
        h1, h2, h3 = st.columns(3)
        late30 = h1.number_input("30-59 days late", min_value=0, max_value=30, step=1, key="late30",
                                 help="Number of times a payment was 30 to 59 days late.")
        late60 = h2.number_input("60-89 days late", min_value=0, max_value=30, step=1, key="late60",
                                 help="Number of times a payment was 60 to 89 days late.")
        late90 = h3.number_input("90+ days late", min_value=0, max_value=30, step=1, key="late90",
                                 help="Number of times a payment was 90 days late or more. 3 or more means automatic rejection.")
        late_code_flag = st.checkbox(
            "Unexplained lateness code in records (96/98)", key="late_code_flag",
            help="The bureau file contains the special codes 96 or 98 instead of a count. The file is then sent to review.",
        )

    with st.container(key="card_personal"):
        card_title("3 · Personal details", "Used for context only. Age is a sensitive field and is flagged as such.")
        p1, p2 = st.columns(2)
        age = p1.number_input("Age (years)", min_value=18, max_value=105, step=1, key="age")
        with p2:
            dependents_declared = st.checkbox("Dependents declared", key="dependents_declared",
                                              help="Untick when the applicant did not say how many people depend on them.")
            if dependents_declared:
                st.session_state.setdefault("dependents", 0)
                dependents = float(st.number_input("Number of dependents", min_value=0, max_value=20, step=1,
                                                   key="dependents"))
            else:
                dependents = np.nan

    with st.container(key="card_settings"):
        card_title("4 · Bank risk policy", "How much risk the bank accepts. Usually set once by the credit manager.")
        s1, s2 = st.columns(2, gap="large")
        risk_cutoff = s1.slider(
            "Risk cut-off (%)", min_value=5.0, max_value=30.0, step=0.5, key="risk_cutoff_pct",
            help="Default risk at which approving and rejecting cost the bank the same. Lower = stricter.",
        ) / 100.0
        review_margin = s2.slider(
            "Review margin (+/- %)", min_value=1.0, max_value=8.0, step=0.5, key="review_margin_pct",
            help="Width of the grey zone around the cut-off where a credit officer decides.",
        ) / 100.0
        approve_below = max(risk_cutoff - review_margin, 0.0)
        reject_from = risk_cutoff + review_margin
        st.markdown(
            f'<p class="idss-hint">Risk below <strong>{approve_below:.1%}</strong>: approve &middot; '
            f"between {approve_below:.1%} and {reject_from:.1%}: officer review &middot; "
            f"from <strong>{reject_from:.1%}</strong>: reject. Bank rules (e.g. 3+ payments 90 days late) "
            "can override the score.</p>",
            unsafe_allow_html=True,
        )

    st.button("Reset all fields", key="reset_form", on_click=_reset_form, type="secondary")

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


# ---------------------------------------------------------------------------
# Explanation tabs
# ---------------------------------------------------------------------------

def render_officer_tab(result: CaseResult) -> None:
    explainer(
        "For the credit officer. Start with the summary, then check which fields pushed the risk up or down, "
        "and how similar past applicants actually behaved."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Combined risk", f"{result.combined_probability:.1%}",
              help="Weighted average of the three models below. This is the number compared with the policy.")
    c2.metric("Logistic regression", f"{result.probabilities['logreg']:.1%}")
    c3.metric("XGBoost", f"{result.probabilities['xgboost']:.1%}")
    c4.metric("Decision tree", f"{result.probabilities['tree']:.1%}")
    c5.metric("Similar applicants who defaulted", f"{result.similar_cases.neighbourhood_default_rate:.1%}",
              help="Share of the 50 most similar past applicants who defaulted. A sanity check on the models.")

    block_title("Officer summary")
    st.markdown(f'<div class="idss-panel">\n\n{result.officer_summary}\n\n</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        block_title("Main factors")
        explainer("Points added to (+) or removed from (−) the default risk by each field. "
                  "Actionable fields are ones the applicant can change; sensitive fields must not drive the decision alone.")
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
        explainer("Ratios computed from the form. A debt-to-income ratio above about 40% is usually a warning sign.")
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

    if result.is_unusual:
        block_title("Unusual profile")
        trigger_labels = {
            "far_from_past_applicants": "Far from past applicants",
            "extreme_value": "Extreme value",
            "outside_observed_range": "Outside observed range",
            "lateness_code": "Unexplained lateness code (96/98)",
        }
        triggers_text = ", ".join(trigger_labels.get(t, t) for t in result.unusual.triggers)
        reasons = "".join(f"<li>{escape(r)}</li>" for r in result.unusual.reasons)
        st.markdown(
            f'<div class="idss-panel warn"><p><strong>Triggers:</strong> {triggers_text}</p><ul>{reasons}</ul>'
            f"<p>Distance score {result.unusual.score:.2f} (threshold {result.unusual.threshold:.2f}). "
            "The models were trained on applicants unlike this one, so check the file by hand.</p></div>",
            unsafe_allow_html=True,
        )

    block_title("Similar past applicants")
    explainer(
        f"The 5 closest past applicants and what happened to them. Among the "
        f"{result.similar_cases.neighbourhood_size} most similar, {result.similar_cases.neighbourhood_default_rate:.1%} "
        f"defaulted (all applicants: {result.similar_cases.base_rate:.1%})."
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
    st.markdown(
        """
        <div class="idss-notice" role="note">
            <div class="icon">!</div>
            <div>
                <div class="t">Draft only. This letter is not sent automatically.</div>
                <div class="d">The system never contacts the customer. A credit officer reviews the draft,
                edits it if needed, and sends it through the bank's usual channel once the final decision is taken.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_letter, col_advice = st.columns([1.1, 1.0], gap="large")

    with col_letter:
        block_title("Draft letter to the customer")
        st.markdown('<span class="idss-status">Status: not sent</span>', unsafe_allow_html=True)
        st.text_area(
            "Letter text (editable)",
            value=result.customer_letter,
            height=420,
            key=f"letter_{abs(hash(result.customer_letter))}",
            label_visibility="collapsed",
        )
        st.download_button(
            "Download draft (.txt)",
            data=result.customer_letter,
            file_name="customer_letter_draft.txt",
            mime="text/plain",
            key="download_letter",
        )

    with col_advice:
        block_title("What would need to change")
        explainer("The smallest realistic changes that would lower the risk enough. "
                  "They also appear in the letter, so the customer knows how to improve a future application.")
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


def render_models_tab(orchestrator: IDSSOrchestrator) -> None:
    """Show ensemble weights and global feature weights/importances."""
    explainer(
        "How the score is built. Three models each estimate the probability of default; the combined risk is "
        "their weighted average. These tables are the same for every applicant."
    )
    block_title("Ensemble weights")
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
        explainer("Positive weights raise the risk, negative weights lower it.")
        st.dataframe(pd.DataFrame(lr_data["coefficients"]), width="stretch", hide_index=True)
    with col_xgb:
        block_title("XGBoost feature importances")
        explainer("How much each field is used by the main model overall.")
        st.dataframe(pd.DataFrame(xgb_data["feature_importances"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def main() -> None:
    inject_css()
    orchestrator = get_orchestrator()

    if "_initialised" not in st.session_state:
        _reset_form()
        st.session_state["_initialised"] = True

    render_nav()

    # Tile 1 (parchment): what it does and how to use it
    with st.container(key="intro_tile"):
        st.markdown(
            '<p class="idss-eyebrow">Retail credit scoring</p>'
            '<h1 class="idss-hero-title">Credit decisions, explained.</h1>'
            '<p class="idss-lead">A decision support tool for credit officers. It recommends; '
            "the officer decides.</p>"
            '<ol class="idss-steps">'
            "<li><span>1</span><b>Enter the applicant</b>Fill in the form from the application file.</li>"
            "<li><span>2</span><b>Watch the recommendation</b>It updates instantly beside the form.</li>"
            "<li><span>3</span><b>Check the reasons</b>See which fields drive the risk.</li>"
            "<li><span>4</span><b>Send the letter yourself</b>Review the draft. Nothing is sent automatically.</li>"
            "</ol>",
            unsafe_allow_html=True,
        )

    # Tile 2 (white): form on the left, sticky live recommendation on the right
    with st.container(key="workspace_tile"):
        anchor("assess")
        section_head("Assess an applicant.", "Every change updates the recommendation on the right.")
        col_form, col_live = st.columns([1.45, 1.0], gap="large")
        with col_form:
            applicant_inputs, risk_cutoff, review_margin = render_applicant_form()

        result = orchestrator.evaluate_applicant(
            applicant_inputs,
            risk_cutoff=risk_cutoff,
            review_margin=review_margin,
        )
        change = _track_change(result)
        if change and change["decision_changed"]:
            st.toast(
                f"Recommendation changed: {DECISION_STYLES[change['from']]['label']} → "
                f"{DECISION_STYLES[result.decision]['label']}"
            )

        with col_live, st.container(key="decision_panel"):
            render_decision_panel(result, change)

    # Tile 3 (parchment): explanations, segmented control
    with st.container(key="results_tile"):
        anchor("explanations")
        section_head("Behind the recommendation.", "For the officer, for the customer, and for the models.")
        tab_officer, tab_customer, tab_models = st.tabs([
            "Officer view",
            "Customer letter",
            "Models",
        ])
        with tab_officer:
            render_officer_tab(result)
        with tab_customer:
            render_customer_tab(result)
        with tab_models:
            render_models_tab(orchestrator)

    with st.container(key="footer_tile"):
        st.markdown(
            '<div class="idss-footer">Intelligent Decision Support Systems · Practical Work 3. '
            "Recommendations support, and never replace, the credit officer's judgement. No message is ever "
            "sent to a customer by this tool. Trained on the “Give Me Some Credit” dataset.</div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
