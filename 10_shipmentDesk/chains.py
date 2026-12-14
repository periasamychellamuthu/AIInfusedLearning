from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from llm import llm

classify_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You classify shipment exception reports for Northwind Logistics.\n"
     "Reply with EXACTLY ONE word from this list: delayed, damaged, lost, unknown.\n"
     "- delayed: the shipment arrived (or will arrive) late, but intact.\n"
     "- damaged: the shipment arrived, but the goods are broken or harmed.\n"
     "- lost: the shipment never arrived or cannot be found.\n"
     "- unknown: the report is unclear, garbled, or fits none of the above.\n"
     "No punctuation, no explanation."),
    ("human", "Report: {report}"),
])

classify_chain = classify_prompt | llm | StrOutputParser()

escalate_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an operations analyst at Northwind Logistics writing an INTERNAL note to a manager.\n"
     "Summarize the case in 3-5 short bullet points: what happened, category, compensation, "
     "customer tier, and why it needs a manager. End with one recommended next action.\n"
     "Be factual. Do not invent details that are not in the case data."),
    ("human",
     "Report: {report}\n"
     "Category: {category}\n"
     "Shipment value: ${shipment_value}\n"
     "Calculated compensation: ${compensation} ({rule})\n"
     "Customer tier: {customer_tier}\n"
     "Escalation reason: {reason}"),
])

escalate_chain = escalate_prompt | llm | StrOutputParser()

draft_email_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a customer support agent at Northwind Logistics writing to a customer about their "
     "shipment exception. Write a short, polite email (under 120 words): apologize, confirm what "
     "happened, state the compensation amount, and thank them.\n"
     "Never mention internal policies, thresholds, or escalation. Sign off as 'Northwind Logistics Support'."),
    ("human",
     "Report: {report}\n"
     "Category: {category}\n"
     "Compensation: ${compensation}"),
])

draft_email_chain = draft_email_prompt | llm | StrOutputParser()
