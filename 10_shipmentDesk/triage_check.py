"""Triage check (Milestone 8).

Feeds four canned reports through the full pipeline and checks each lands on its
stated expected outcome. If one fails, look at the threshold check or category
branch in pipeline.py first -- that's almost always where the bug is.
"""
from pipeline import process_exception
from session import reset_log, generate_daily_summary

SCENARIOS = [
    {
        "name": "Mild delay",
        "report": "My package was due on Tuesday but arrived on Wednesday. Everything inside was fine.",
        "shipment_value": 180.0,
        "customer_tier": "standard",
        "expected_category": "delayed",
        "expected_escalated": False,
    },
    {
        "name": "High-value loss",
        "report": "Tracking has shown 'in transit' for 3 weeks and the shipment never arrived. "
                  "The carrier says they cannot locate it.",
        "shipment_value": 4500.0,
        "customer_tier": "premium",
        "expected_category": "lost",
        "expected_escalated": True,
    },
    {
        "name": "Minor damage",
        "report": "The box arrived dented and one of the four mugs inside has a small chip.",
        "shipment_value": 120.0,
        "customer_tier": "standard",
        "expected_category": "damaged",
        "expected_escalated": False,
    },
    {
        "name": "Garbled report",
        "report": "hello?? the thing w/ blue ... idk #4471 pls callback asap zzz",
        "shipment_value": 40.0,
        "customer_tier": "standard",
        "expected_category": "unknown",
        "expected_escalated": True,
    },
]


def main():
    reset_log()
    failures = 0

    for s in SCENARIOS:
        result = process_exception(s["report"], s["shipment_value"], s["customer_tier"])

        category_ok = result["category"] == s["expected_category"]
        escalation_ok = result["escalated"] == s["expected_escalated"]
        passed = category_ok and escalation_ok
        if not passed:
            failures += 1

        expected_route = "ESCALATE" if s["expected_escalated"] else "AUTO-RESOLVE"
        actual_route = "ESCALATE" if result["escalated"] else "AUTO-RESOLVE"

        print(f"\n[{'PASS' if passed else 'FAIL'}] {s['name']}")
        print(f"  category : expected {s['expected_category']:<8} got {result['category']:<8} "
              f"{'ok' if category_ok else '<-- WRONG'}")
        print(f"  route    : expected {expected_route:<12} got {actual_route:<12} "
              f"{'ok' if escalation_ok else '<-- WRONG'}")
        print(f"  reason   : {result['reason']}")

    summary = generate_daily_summary()
    print("\n--- Daily summary after the check ---")
    print(f"  exceptions        : {summary['total_exceptions']}")
    print(f"  paid              : ${summary['total_compensation_paid']:.2f}")
    print(f"  pending review    : ${summary['compensation_pending_review']:.2f}")
    print(f"  escalation rate   : {summary['escalation_rate']}%")
    print(f"  costliest category: {summary['costliest_category']}")

    print(f"\nTRIAGE CHECK: {'PASSED' if failures == 0 else f'FAILED ({failures} of {len(SCENARIOS)})'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
