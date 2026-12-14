import json
from clients import getClient, getModel
from tools import detect_filler_words, check_star_structure, score_relevance

client = getClient()
model = getModel()
SESSION = []

# 1. The tool "menu" the LLM sees. It only picks WHICH tools to call;
#    we fill in the arguments ourselves (see run_tool) so the LLM can't
#    paraphrase the answer or invent keywords before scoring.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "detect_filler_words",
            "description": "Counts filler words (um, uh, like, basically...) in the candidate's answer.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_star_structure",
            "description": "Checks if a BEHAVIORAL answer ('tell me about a time...') covers "
                           "Situation, Task, Action, Result. Skip for purely technical questions.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "score_relevance",
            "description": "Scores 0-100 how many expected concepts for the question appear in the answer.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

SYSTEM_PROMPT = """You are InterviewIQ, a friendly mock-interview coach.
For each candidate answer, call the evaluation tools that are relevant:
- Always call detect_filler_words and score_relevance.
- Call check_star_structure only for behavioral questions.
Then, using ONLY the tool results, write 2-4 sentences of short, encouraging feedback:
one thing done well, and one concrete thing to improve. Do not invent scores."""

COACH_PROMPT = """You are InterviewIQ's coach. The candidate will ask about their mock-interview session.
Answer using ONLY the session data provided. Never invent scores or questions.
The 'Weakest area' line is pre-computed and correct: if asked about the weakest area, use it.
Keep replies short, specific, and encouraging."""


# 2. Executor: maps the tool name the LLM chose to the real Python function.
def run_tool(name, answer, expected_keywords):
    if name == "detect_filler_words":
        return detect_filler_words(answer)
    if name == "check_star_structure":
        return check_star_structure(answer)
    if name == "score_relevance":
        return score_relevance(answer, expected_keywords)
    return {"error": f"unknown tool {name}"}


# 3. The tool-calling loop.
def evaluate_answer(question, answer, expected_keywords, max_steps=5):
    """Returns (feedback_text, tool_results) where tool_results = {tool_name: result_dict}."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nCandidate's answer: {answer}"},
    ]
    tool_results = {}

    for _ in range(max_steps):
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        msg = response.choices[0].message

        # No tool calls -> the LLM has written its final feedback.
        if not msg.tool_calls:
            feedback = msg.content
            SESSION.append({
                "question": question,
                "answer": answer,
                "feedback": feedback,
                "relevance_score": tool_results.get("score_relevance", {}).get("relevance_score", 0),
                "tool_results": tool_results,
            })
            return feedback, tool_results

        # Echo the assistant's tool request back into history (required by the API).
        tool_calls_list = []
        for tc in msg.tool_calls:
            tool_calls_list.append({
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments}
            })

        msg_content = msg.content or ""

        messages.append({
            "role": "assistant",
            "content": msg_content,
            "tool_calls": tool_calls_list
        })

        # Run each requested tool and send its result back, matched by tool_call_id.
        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, answer, expected_keywords)
            tool_results[tc.function.name] = result
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})

    return "Sorry, I couldn't finish evaluating that answer.", tool_results

def reset_session():
    """clear memory to start a fresh interview session"""
    SESSION.clear()

def compute_stats():
    """Real aggregation over the whole session: average relevance + weakest area."""
    if not SESSION:
        return None
    scores = [r["relevance_score"] for r in SESSION]
    weakest = min(SESSION, key = lambda r : r["relevance_score"])
    return {
        "questions_answered": len(SESSION),
        "average_relevance": round(sum(scores) / len(scores), 1),
        "weakest_area": weakest["question"],
        "weakest_score": weakest["relevance_score"],
    }

def build_session_context():
    """Turns SESSION + stats into a numbered text block the LLM can read."""
    lines = []
    for i, r in enumerate(SESSION, 1):
        tr = r["tool_results"]
        fillers = tr.get("detect_filler_words", {}).get("filler_count", "-")
        missing = tr.get("score_relevance", {}).get("missing_keywords", [])
        line = (f"{i}. Q: {r['question']}\n"
                f"   Answer: {r['answer']}\n"
                f"   Relevance: {r['relevance_score']} | Fillers: {fillers} | Missing concepts: {missing}")
        if "check_star_structure" in tr:
            line += f" | STAR missing: {tr['check_star_structure'].get('missing', [])}"
        lines.append(line)

    stats = compute_stats()
    lines.append(f"\nQuestions answered: {stats['questions_answered']}")
    lines.append(f"Average relevance: {stats['average_relevance']}")
    lines.append(f"Weakest area: {stats['weakest_area']} (relevance {stats['weakest_score']})")
    return "\n".join(lines)

def generate_final_report():
    """Returns (report_text, stats)."""
    stats = compute_stats()
    if stats is None:
        return "No answers evaluated yet.", None

    messages = [
        {"role": "system", "content": COACH_PROMPT},
        {"role": "user", "content": f"Session data:\n{build_session_context()}\n\n"
                                    "Write a short final report: average relevance, the weakest area "
                                    "and why, one strength, and 2 concrete tips."},
    ]
    response = client.chat.completions.create(model=model, messages=messages)  # no tools
    return response.choices[0].message.content, stats

def ask_agent(user_question):
    if not SESSION:
        return "You haven't answered any questions yet. Answer one first!"

    messages = [
        {"role": "system", "content": COACH_PROMPT},
        {"role": "user", "content": f"Session data:\n{build_session_context()}\n\n"
                                    f"Candidate asks: {user_question}"},
    ]
    response = client.chat.completions.create(model=model, messages=messages)  # no tools
    return response.choices[0].message.content
