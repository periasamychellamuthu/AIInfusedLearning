"""Memory check (Milestone 10).

Scores a deliberately WEAK answer first and a STRONG answer last, then asks the
meta-question. An agent that only looks at the latest turn would name the strong
(most recent) question; a correct agent names the weak one.
"""
from agent import reset_session, evaluate_answer, compute_stats, ask_agent
from interview_bank import get_question

WEAK = ("process_thread",
        "Um, like, a process is basically a program and a thread is, uh, also kind of a program.")
STRONG = ("url_shortener",
          "I would generate a short hash for each URL and store the mapping in a database. "
          "On a request, I look up the hash and redirect. I handle collision by retrying with "
          "a new hash, and add a cache for popular links.")

# Words that identify each question in the coach's free-text reply.
WEAK_TERMS = ["process", "thread"]
STRONG_TERMS = ["url", "shortener"]


def main():
    reset_session()

    for qid, answer in (WEAK, STRONG):  # weak first, strong = most recent
        q = get_question(qid)
        evaluate_answer(q["question"], answer, q["expected_keywords"])

    weak_q = get_question(WEAK[0])["question"]
    strong_q = get_question(STRONG[0])["question"]

    # Check 1: the Python aggregation picks the weak question.
    stats = compute_stats()
    print("Stats:", stats)
    agg_ok = stats["weakest_area"] == weak_q

    # Check 2: the LLM's answer to the meta-question names the weak question.
    reply = ask_agent("What's my weakest area so far?")
    print("\nCoach reply:\n", reply)
    text = reply.lower()
    llm_ok = all(t in text for t in WEAK_TERMS)

    print("\n--- RESULT ---")
    print(f"Aggregation names weak question : {'PASS' if agg_ok else 'FAIL'}")
    print(f"Coach reply names weak question : {'PASS' if llm_ok else 'FAIL'}")
    if not llm_ok and all(t in text for t in STRONG_TERMS):
        print(f"(Reply seems to talk about the most recent question: {strong_q!r})")

    passed = agg_ok and llm_ok
    print("\nMEMORY CHECK:", "PASSED" if passed else "FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
