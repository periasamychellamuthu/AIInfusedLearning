import gradio as gr

from agent import SESSION, evaluate_answer, ask_agent, generate_final_report, reset_session
from interview_bank import QUESTIONS

SCORECARD_HEADERS = ["#", "Question", "Relevance", "Fillers", "STAR"]

def question_text(idx):
    if idx >= len(QUESTIONS):
        return "### All questions answered! Ask the coach a question or pull the final report."
    q = QUESTIONS[idx]
    return f"### Question {idx + 1} of {len(QUESTIONS)} ({q['category']})\n\n{q['question']}"

def scorecard_rows():
    rows = []
    for i, r in enumerate(SESSION, 1):
        tr = r["tool_results"]
        fillers = tr.get("detect_filler_words", {}).get("filler_count", "-")
        star = tr.get("check_star_structure", {}).get("star_score", "n/a")
        rows.append([i, r["question"], r["relevance_score"], fillers, star])
    return rows


def on_submit(answer, idx):
    if idx >= len(QUESTIONS):
        return question_text(idx), "", "No more questions.", scorecard_rows(), idx
    if not answer.strip():
        return question_text(idx), answer, "Please type an answer first.", scorecard_rows(), idx
    q = QUESTIONS[idx]
    feedback, _ = evaluate_answer(q["question"], answer, q["expected_keywords"])
    idx += 1
    return question_text(idx), "", feedback, scorecard_rows(), idx

def on_ask(user_question):
    if not user_question.strip():
        return "Type a question for the coach first."
    return ask_agent(user_question)

def on_report():
    report, _ = generate_final_report()
    return report

def on_reset():
    reset_session()
    return question_text(0), "", "", [], "", "", 0

with gr.Blocks(title="InterviewIQ") as demo:
    gr.Markdown("# InterviewIQ: Mock Interview Coach")
    idx_state = gr.State(0)
    with gr.Row():
        with gr.Column(scale=3):
            question_md = gr.Markdown(question_text(0))
            answer_box = gr.Textbox(label="Your answer", lines=6, placeholder="Type your answer here...")
            submit_btn = gr.Button("Submit answer", variant="primary")
            feedback_md = gr.Markdown(label="Feedback")
        with gr.Column(scale=2):
            gr.Markdown("### Scorecard")
            scorecard = gr.Dataframe(headers=SCORECARD_HEADERS, value=[], interactive=False)
    gr.Markdown("---\n### Ask the coach")
    with gr.Row():
        meta_box = gr.Textbox(label="Question for the coach", placeholder="How am I doing so far?", scale=4)
        ask_btn = gr.Button("Ask", scale=1)
    coach_md = gr.Markdown()
    gr.Markdown("---")
    with gr.Row():
        report_btn = gr.Button("Get final report", variant="primary")
        reset_btn = gr.Button("Start over")
    report_md = gr.Markdown()

    submit_btn.click(on_submit,
                     inputs=[answer_box, idx_state],
                     outputs=[question_md, answer_box, feedback_md, scorecard, idx_state])
    ask_btn.click(on_ask, inputs=meta_box, outputs=coach_md)
    report_btn.click(on_report, inputs=None, outputs=report_md)
    reset_btn.click(on_reset, inputs=None,
                    outputs=[question_md, answer_box, feedback_md, scorecard, coach_md, report_md, idx_state])


if __name__ == "__main__":
    demo.launch()

