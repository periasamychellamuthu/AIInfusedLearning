from chains import classify_chain, escalate_chain, draft_email_chain
from tools import (calculate_damage_compensation, 
                   calculate_delay_compensation, 
                   calculate_lost_compensation
                   )
from session import log_exception

VALID_CATEGORIES = {"delayed", "damaged", "lost", "unknown"}

COMPENSATION_FUNCTIONS = {
    "delayed": calculate_delay_compensation,
    "damaged": calculate_damage_compensation,
    "lost": calculate_lost_compensation
}

ESCALATION_THRESHOLDS = {
    "premium": 200.0,
    "standard": 500.0
}

def process_exception(report_text: str, shipment_value: float, customer_tier: str):
    steps = []

    raw_label = classify_chain.invoke({"report":report_text})
    category = raw_label.strip().lower()
    if category not in VALID_CATEGORIES:
        steps.append(f"Classifier returned {raw_label!r}; treating as unknown")
        category = "unknown"
    steps.append(f"Classified as: {category}")

    if category in COMPENSATION_FUNCTIONS:
        compensation = COMPENSATION_FUNCTIONS[category](shipment_value)
        steps.append(f"Compensation: ${compensation['compensation']:.2f} ({compensation['rule']})")
    else:
        compensation = {
            "category":"unknown",
            "shipment_value": shipment_value,
            "compensation": 0.0,
            "capped": False,
            "rule": "no automatic compensation for unclassified report"
        }
        steps.append("No automatic compensation (unknown category)")

    amount = compensation['compensation']
    threshold = ESCALATION_THRESHOLDS.get(customer_tier, ESCALATION_THRESHOLDS["standard"])

    if category == "unknown":
        escalate = True
        reason = "report could not be classified"
    elif amount > threshold:
        escalate = True
        reason = f"compensation ${amount:.2f} exceeds the {customer_tier} threshold of ${threshold:.2f}"
    else:
        escalate = False
        reason = f"compensation ${amount:.2f} is within the {customer_tier} threshold of ${threshold:.2f}"

    steps.append(f"Decision: {'ESCALATE' if escalate else 'AUTO-RESOLVE'} ({reason})")


    chain_input = {
        "report": report_text,
        "category": category,
        "shipment_value": f"{shipment_value:.2f}",
        "compensation": f"{amount:.2f}",
        "rule": compensation["rule"],
        "customer_tier": customer_tier,
        "reason": reason
    }

    if escalate:
        message = escalate_chain.invoke(chain_input)
        steps.append("Drafted internal escalation note for a manager")
    else:
        message = draft_email_chain.invoke(chain_input)
        steps.append("Drafted customer mail")



    result = {
        "report": report_text,
        "shipment_value": shipment_value,
        "customer_tier": customer_tier,
        "category": category,
        "compensation": compensation,
        "steps": steps,
        "reason": reason,
        "message": message,
        "escalated": escalate
    }
    log_exception(result)
    return result
    