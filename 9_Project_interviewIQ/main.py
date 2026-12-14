"""CLI demo: evaluate a few answers, show session memory, ask meta-questions, print the final report."""
import json

from agent import SESSION, evaluate_answer, compute_stats, ask_agent, generate_final_report
from interview_bank import get_question

# (question id, candidate's answer) — one medium, one weak, one strong.
SAMPLE_ANSWERS = [
    ("outage",
     "Um, so basically when I was at my previous company, the payment service went down. "
     "My responsibility was to restore it. I decided to rollback the last deploy and "
     "like found the root cause in a config change. As a result, downtime reduced to 10 minutes."),
    ("process_thread",
     "Um, like, a process is basically a program and a thread is, uh, also kind of a program."),
    ("url_shortener",
     "I would generate a short hash for each URL and store the mapping in a database. "
     "On a request, I look up the hash and redirect. I handle collision by retrying with "
     "a new hash, and add a cache for popular links."),
]


if __name__ == "__main__":
    for qid, answer in SAMPLE_ANSWERS:
        q = get_question(qid)
        feedback, _ = evaluate_answer(q["question"], answer, q["expected_keywords"])
        print(f"\nQ: {q['question']}\nFEEDBACK: {feedback}")

    print(f"\n=== SESSION MEMORY ({len(SESSION)} records) ===")
    for i, r in enumerate(SESSION, 1):
        fillers = r["tool_results"].get("detect_filler_words", {}).get("filler_count", "-")
        print(f"{i}. {r['question']}\n   relevance={r['relevance_score']}  fillers={fillers}")

    print("\n=== STATS ===")
    print(json.dumps(compute_stats(), indent=2))

    print("\n=== ASK: How am I doing so far? ===")
    print(ask_agent("How am I doing so far?"))

    print("\n=== ASK: What was the second question I answered? ===")
    print(ask_agent("What was the second question I answered?"))

    print("\n=== FINAL REPORT ===")
    report, _ = generate_final_report()
    print(report)
