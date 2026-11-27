"""
Rule-based Customer Retention Recommendation Engine.
Combines predicted churn risk tier with observed customer attributes to produce
transparent, configurable retention strategies.

Note: Recommendations represent business-rule heuristics and are NOT guarantees
of churn prevention. Never fabricates complaints or satisfaction scores.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from config.config import DEFAULT_RETENTION_CONFIG


def generate_customer_recommendation(
    customer: dict[str, Any],
    churn_probability: float,
    risk_category: str,
    retention_config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Generate a tailored retention strategy for a single customer.
    """
    cfg = {**DEFAULT_RETENTION_CONFIG, **(retention_config or {})}
    max_discount = int(cfg.get("max_discount_pct", 15))
    allow_contract = bool(cfg.get("allow_contract_incentive", True))
    allow_bundle = bool(cfg.get("allow_service_bundle_offer", True))
    high_clv_cutoff = float(cfg.get("prioritize_high_clv_threshold", 65.0))

    contract = str(customer.get("Contract", "")).strip()
    tenure = float(pd.to_numeric(customer.get("tenure", 0), errors="coerce") or 0)
    monthly_charges = float(pd.to_numeric(customer.get("MonthlyCharges", 0), errors="coerce") or 0)
    payment_method = str(customer.get("PaymentMethod", "")).strip()
    internet = str(customer.get("InternetService", "")).strip()
    tech_support = str(customer.get("TechSupport", "")).strip()
    online_security = str(customer.get("OnlineSecurity", "")).strip()
    paperless = str(customer.get("PaperlessBilling", "")).strip()

    reasons: list[str] = []
    actions: list[str] = []

    is_high_mrr = monthly_charges >= high_clv_cutoff

    if risk_category == "High Risk":
        priority = "Critical" if is_high_mrr else "High"
        strategy = "Proactive Retention Outreach & Plan Optimization"

        actions.append("Assign priority retention specialist outreach within 48 hours")
        if contract.lower() == "month-to-month":
            reasons.append("Customer is on a flexible Month-to-month contract with low switching friction.")
            if allow_contract:
                actions.append(
                    f"Offer 1-year contract upgrade with up to {max_discount}% loyalty rate lock"
                )
            else:
                actions.append("Present annual plan stability benefits and price-lock options")
        if tenure <= 12:
            reasons.append(f"Short tenure ({int(tenure)} months) places customer in early onboarding drop-off window.")
            actions.append("Schedule onboarding check-in and plan-fit review")
        if monthly_charges >= high_clv_cutoff:
            reasons.append(f"High monthly spend (${monthly_charges:.2f}/mo) creates price sensitivity risk.")
            actions.append("Evaluate right-sized plan tier or targeted bill credit review")
        if internet.lower() == "fiber optic" and tech_support.lower() == "no":
            reasons.append("Fiber optic subscriber without Tech Support add-on.")
            if allow_bundle:
                actions.append("Offer complimentary 3-month Tech Support / Online Security trial")
        if "electronic check" in payment_method.lower():
            reasons.append("Manual Electronic check billing is associated with higher payment friction.")
            actions.append("Encourage Auto-Pay enrollment with a one-time onboarding credit")

        if not reasons:
            reasons.append(
                f"Model estimates elevated churn probability ({churn_probability * 100:.1f}%) across combined account attributes."
            )

        estimated_monthly_at_risk = round(monthly_charges * churn_probability, 2)
        opportunity_note = (
            f"Est. ${monthly_charges:.2f}/mo (${monthly_charges * 12:.0f}/yr) recurring spend in High-Risk segment "
            f"(prob-weighted exposure: ${estimated_monthly_at_risk:.2f}/mo). Heuristic estimate; outcome not guaranteed."
        )

    elif risk_category == "Medium Risk":
        priority = "Medium"
        strategy = "Engagement & Value-Add Bundling"

        if contract.lower() == "month-to-month" and allow_contract:
            reasons.append("Month-to-month billing leaves account open to competitor switching.")
            actions.append(f"Propose 1-year commitment with modest loyalty perk (up to {max(5, max_discount // 2)}% credit)")
        if internet.lower() != "no" and (online_security.lower() == "no" or tech_support.lower() == "no") and allow_bundle:
            reasons.append("Account lacks protection/support add-ons that improve service stickiness.")
            actions.append("Recommend discounted Security + Tech Support value bundle")
        if "electronic check" in payment_method.lower() or paperless.lower() == "yes":
            reasons.append("Billing experience can be streamlined via automatic payments.")
            actions.append("Promote Auto-Pay convenience & loyalty points")
        if not actions:
            actions.append("Enroll in proactive quarterly account health check and loyalty rewards")
            reasons.append(
                f"Moderate churn risk ({churn_probability * 100:.1f}%) warrants preventive engagement."
            )

        estimated_monthly_at_risk = round(monthly_charges * churn_probability, 2)
        opportunity_note = (
            f"Est. ${monthly_charges:.2f}/mo account value; preventive engagement targets "
            f"${estimated_monthly_at_risk:.2f}/mo risk-weighted MRR."
        )

    else:
        priority = "Low"
        strategy = "Loyalty Nurture & Ethical Cross-Sell"
        reasons.append(
            f"Low predicted churn risk ({churn_probability * 100:.1f}%) indicates stable account profile."
        )
        if internet.lower() != "no" and (online_security.lower() == "no" or tech_support.lower() == "no") and allow_bundle:
            actions.append("Suggest value-aligned cross-sell (Online Security / Device Protection)")
        elif tenure >= 24:
            actions.append("Invite to VIP loyalty tier / referral reward program")
        else:
            actions.append("Maintain standard engagement and annual plan satisfaction check")

        opportunity_note = (
            f"Stable account contributing ${monthly_charges:.2f}/mo; candidate for retention nurture or cross-sell."
        )

    return {
        "risk_category": risk_category,
        "priority": priority,
        "strategy": strategy,
        "recommended_action": " | ".join(actions),
        "explanation": " ".join(reasons),
        "estimated_opportunity": opportunity_note,
        "disclaimer": "Rule-based business recommendation; discounts or outreach do not guarantee churn prevention.",
    }


def generate_bulk_recommendations(
    df: pd.DataFrame,
    prob_col: str = "churn_probability",
    risk_col: str = "risk_category",
    retention_config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """Apply the rule-based retention engine across a scored customer DataFrame."""
    records = []
    for _, row in df.iterrows():
        rec = generate_customer_recommendation(
            customer=row.to_dict(),
            churn_probability=float(row.get(prob_col, 0.0)),
            risk_category=str(row.get(risk_col, "Low Risk")),
            retention_config=retention_config,
        )
        records.append(
            {
                "retention_priority": rec["priority"],
                "retention_strategy": rec["strategy"],
                "recommended_action": rec["recommended_action"],
                "recommendation_reason": rec["explanation"],
                "retention_opportunity": rec["estimated_opportunity"],
            }
        )
    rec_df = pd.DataFrame(records, index=df.index)
    return pd.concat([df.copy(), rec_df], axis=1)
