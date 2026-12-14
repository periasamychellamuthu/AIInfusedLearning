"""Interview question bank: each question has the concepts a good answer should mention.

expected_keywords feed score_relevance, so keep them short, lowercase phrases
that would literally appear in a good spoken answer.
"""

QUESTIONS = [
    {
        "id": "outage",
        "category": "behavioral",
        "question": "Tell me about a time you handled a production outage.",
        "expected_keywords": ["monitoring", "root cause", "rollback", "communication", "postmortem"],
    },
    {
        "id": "process_thread",
        "category": "technical",
        "question": "What is the difference between a process and a thread?",
        "expected_keywords": ["memory", "shared", "lightweight", "context switch", "isolation"],
    },
    {
        "id": "url_shortener",
        "category": "system design",
        "question": "How would you design a URL shortener?",
        "expected_keywords": ["hash", "database", "redirect", "collision", "cache"],
    },
    {
        "id": "conflict",
        "category": "behavioral",
        "question": "Tell me about a time you disagreed with a teammate.",
        "expected_keywords": ["listened", "data", "compromise", "outcome", "relationship"],
    },
    {
        "id": "rest_api",
        "category": "technical",
        "question": "What makes a REST API well designed?",
        "expected_keywords": ["resources", "http methods", "status codes", "stateless", "versioning"],
    },
]


def get_question(question_id):
    """Look up one question dict by its id."""
    for q in QUESTIONS:
        if q["id"] == question_id:
            return q
    raise KeyError(f"No question with id {question_id!r}")
