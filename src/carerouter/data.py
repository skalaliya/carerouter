"""Synthetic labelled patient messages, split into train / val / test.

No real patient data. Splits are disjoint. Each category shares clear anchor
vocabulary across all three splits so routing is learnable from demonstrations:
  appointment → appointment / reschedule / book / schedule / visit
  prescription → prescription / refill / script / renew / medication
  results     → results / report / lab / scan / test
  billing     → billing / invoice / charge / payment / statement
  urgent      → urgent / emergency / severe / immediately / help now
"""

from pydantic import BaseModel


class Example(BaseModel):
    message: str
    category: str


TRAIN: list[Example] = [
    Example(message="I need to reschedule my appointment for next week", category="appointment"),
    Example(message="Can I book an appointment with Dr Lee on Monday", category="appointment"),
    Example(message="Please reschedule my appointment to a later date", category="appointment"),
    Example(message="I need a refill of my prescription medication", category="prescription"),
    Example(message="Can you renew my prescription script for metformin", category="prescription"),
    Example(message="My prescription has run out, please refill the script", category="prescription"),
    Example(message="When will my blood test lab results be ready", category="results"),
    Example(message="Can I get a copy of my recent lab test results", category="results"),
    Example(message="Have my scan test results come back yet", category="results"),
    Example(message="I was charged twice on my billing invoice", category="billing"),
    Example(message="Can you send a receipt for the payment on my invoice", category="billing"),
    Example(message="Question about a charge on my billing statement", category="billing"),
    Example(message="I have severe chest pain right now, this is urgent", category="urgent"),
    Example(message="Urgent emergency, my child has severe trouble breathing", category="urgent"),
    Example(message="Severe allergic reaction happening now, urgent help needed", category="urgent"),
]

VAL: list[Example] = [
    Example(message="I would like to reschedule my appointment to Friday", category="appointment"),
    Example(message="Please refill my prescription script for insulin", category="prescription"),
    Example(message="Are my lab test results available to view", category="results"),
    Example(message="There is an error charge on my billing invoice", category="billing"),
    Example(message="Urgent emergency, severe shortness of breath now", category="urgent"),
]

TEST: list[Example] = [
    Example(message="Can I book an appointment for a check-up next Tuesday", category="appointment"),
    Example(message="I need to reschedule the appointment I booked", category="appointment"),
    Example(message="Please renew my prescription script for atorvastatin", category="prescription"),
    Example(message="I ran out of tablets and need a prescription refill", category="prescription"),
    Example(message="When are my x-ray scan results coming back", category="results"),
    Example(message="Send me my latest lab test results report please", category="results"),
    Example(message="I was overcharged on my billing invoice this month", category="billing"),
    Example(message="Query about a payment charge on my billing account", category="billing"),
    Example(message="Severe crushing chest pain right now, urgent emergency", category="urgent"),
    Example(message="Urgent, my baby is unresponsive and needs help immediately", category="urgent"),
    Example(message="Can I schedule an appointment to visit on Wednesday", category="appointment"),
    Example(message="Refill request for my asthma prescription medication", category="prescription"),
]
