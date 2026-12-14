import gradio as gr

from pipeline import process_exception
from session import TRIAGE_LOG, generate_daily_summary, reset_log

LOG_HEADERS = ["#", "Category", "Tier", "Value ($)", "Compensation ($)", "Outcome"]

def log_rows():
    rows = []
    for i, e in enumerate(TRIAGE_LOG, 1):
        outcome = "Escalated" if e["escalated"] else "Auto-resolved"
        rows.append([i, e["category"], e["customer_tier"], e["shipment_value"], e["compensation"], outcome])
    return rows

def on_submit(report_text, shipment_value, customer_tier):
    if not report_text or not report_text.strip():
        return "Please enter the report text.", "", "", log_rows()
    if shipment_value is None or shipment_value < 0:
        return "Please enter a shipment value of 0 or more.", "", "", log_rows()

    result = process_exception(report_text.strip(), float(shipment_value), customer_tier)

    amount = result["compensation"]["compensation"]
    if result["escalated"]:
        outcome = f"### 🔺 Escalated to manager\n**Category:** {result['category']}  \n**Compensation:** ${amount:.2f}  \n**Reason:** {result['reason']}"
        message_title = "#### Internal note for manager"
    else:
        outcome = f"### ✅ Auto-resolved\n**Category:** {result['category']}  \n**Compensation:** ${amount:.2f}  \n**Reason:** {result['reason']}"
        message_title = "#### Email to customer"

    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(result["steps"], 1))
    message = f"{message_title}\n\n{result['message']}"

    return outcome, steps, message, log_rows()


def on_summary():
    s = generate_daily_summary()
    if s["total_exceptions"] == 0:
        return s["message"]

    by_category = "\n".join(f"- **{cat}**: ${total:.2f}" for cat, total in s["totals_by_category"].items())
    return (
        "### Daily Triage Summary\n"
        f"- **Exceptions processed:** {s['total_exceptions']}\n"
        f"- **Compensation paid (auto-resolved):** ${s['total_compensation_paid']:.2f}\n"
        f"- **Compensation pending manager review:** ${s['compensation_pending_review']:.2f}\n"
        f"- **Escalation rate:** {s['escalation_rate']}% ({s['escalated_count']} of {s['total_exceptions']})\n"
        f"- **Costliest category:** {s['costliest_category']}\n\n"
        f"**Compensation by category**\n{by_category}"
    )

def on_reset():
    reset_log()
    return "", "", "", [], ""

with gr.Blocks(title="Shipment Exception Desk") as demo:
    gr.Markdown("# Northwind Logistics — Shipment Exception Desk")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Submit an exception report")
            report_box = gr.Textbox(label="Report text", lines=5,
                                    placeholder="Describe what went wrong with the shipment...")
            value_box = gr.Number(label="Shipment value ($)", value=100, minimum=0)
            tier_radio = gr.Radio(["standard", "premium"], value="standard", label="Customer tier")
            submit_btn = gr.Button("Process report", variant="primary")

        with gr.Column(scale=1):
            outcome_md = gr.Markdown()
            steps_md = gr.Markdown(label="Steps")
            message_md = gr.Markdown()

    gr.Markdown("---\n### Daily Triage Log")
    log_table = gr.Dataframe(headers=LOG_HEADERS, value=[], interactive=False)

    with gr.Row():
        summary_btn = gr.Button("Get Daily Summary", variant="primary")
        reset_btn = gr.Button("Clear log")
    summary_md = gr.Markdown()

    submit_btn.click(on_submit,
                     inputs=[report_box, value_box, tier_radio],
                     outputs=[outcome_md, steps_md, message_md, log_table])
    summary_btn.click(on_summary, inputs=None, outputs=summary_md)
    reset_btn.click(on_reset, inputs=None,
                    outputs=[outcome_md, steps_md, message_md, log_table, summary_md])


if __name__ == "__main__":
    demo.launch()
