TRIAGE_LOG = []

def log_exception(result:dict) -> None:
    TRIAGE_LOG.append({
        "category": result["category"],
        "customer_tier": result["customer_tier"],
        "shipment_value": result["shipment_value"],
        "compensation": result["compensation"]["compensation"],
        "escalated": result["escalated"],
        "reason": result["reason"],
        "report": result["report"]
    })

def reset_log() -> None:
    TRIAGE_LOG.clear()

def generate_daily_summary() -> dict:
    if not TRIAGE_LOG:
        return {"total_exceptions":0, "message":"No exceptions processed yet."}

    total_exceptions = len(TRIAGE_LOG)
    escalated_count = sum(1 for e in TRIAGE_LOG if e["escalated"])

    paid = [e for e in TRIAGE_LOG if not e["escalated"]]
    total_paid = round(sum(e["compensation"] for e in paid),2)

    pending_review = round(sum(e["compensation"] for e in TRIAGE_LOG if e["escalated"]),2)

    totals_by_category = {}
    for e in TRIAGE_LOG:
        cat = e["category"]
        totals_by_category[cat] = totals_by_category.get(cat, 0) + e["compensation"]

    costliest_category = max(totals_by_category, key = totals_by_category.get)

    return  {
        "total_exceptions": total_exceptions,
        "total_compensation_paid": total_paid,
        "compensation_pending_review": pending_review,
        "escalation_rate": round(escalated_count / total_exceptions * 100, 1),
        "escalated_count": escalated_count,
        "totals_by_category": {k: round(v,2) for k,v in totals_by_category.items()},
        "costliest_category": costliest_category,
    }