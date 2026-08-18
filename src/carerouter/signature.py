"""The task signature — the DSPy abstraction: declare inputs/outputs, not a prompt."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Signature:
    """A declarative task spec. Mirrors dspy.Signature ('message -> category')."""

    input_field: str
    output_field: str
    instruction: str


ROUTE = Signature(
    input_field="message",
    output_field="category",
    instruction="Route an inbound patient message to the correct queue.",
)
