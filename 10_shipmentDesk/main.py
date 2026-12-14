from pipeline import process_exception
from session import generate_daily_summary
import json

SAMPLE_REPORTS = [
    ("My order was supposed to arrive Monday but showed up on Thursday. Everything inside is fine.", 250.0, "standard"),
    ("The box arrived crushed and two of the ceramic plates inside are shattered.", 300.0, "standard"),
    ("Tracking has said 'in transit' for three weeks and the package never arrived.", 3000.0, "premium"),
    ("asdf shipment ??? blue thing maybe wrong idk call me", 120.0, "standard"),
]

if __name__ == "__main__":
    for text, value, tier in SAMPLE_REPORTS:
        result = process_exception(text, value, tier)
        print(f"\nREPORT: {text}")
        print(f"  value=${value:.2f}  tier={tier}")
        for step in result["steps"]:
            print(f"  - {step}")
        label= "MANAGER NOTE" if result["escalated"] else "CUSTOMER EMAIL"
        print(f"\n --- {label} ---\n{result['message']}")

    print(f"\n=== DAILY SUMMARY ===")
    print(json.dumps(generate_daily_summary(), indent=2))
