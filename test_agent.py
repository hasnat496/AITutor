import os
import json
import asyncio
from dotenv import load_dotenv
from pydantic import BaseModel
from openai import AsyncOpenAI

from agents import Agent, Runner
from agents.exceptions import InputGuardrailTripwireTriggered

# ------------------------------
# Load environment variables
# ------------------------------
load_dotenv(".env")
api_key = os.getenv("GROQ_KEY")

# ------------------------------
# Async Groq client
# ------------------------------
client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key
)

# ------------------------------
# Model wrapper
# ------------------------------
from agents import OpenAIChatCompletionsModel

model = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=client,
)

# ------------------------------
# Pydantic models
# ------------------------------
class HomeworkOutput(BaseModel):
    is_homework: bool
    reasoning: str

# ------------------------------
# Guardrail agent
# ------------------------------
guardrail_agent = Agent(
    name="Homework Guardrail",
    instructions=(
        "Determine if the user's query is an academic question suitable for a tutor. "
        "Include both homework and study questions. "
        "Answer ONLY with valid JSON:\n"
        '{\n'
        '  "is_homework": true or false,\n'
        '  "reasoning": "Explain why in 1-2 sentences"\n'
        '}\n'
        "Do NOT include anything else. Only JSON."
    ),
    model=model
)


# ------------------------------
# Specialist agents (no schemas)
# ------------------------------
math_tutor_agent = Agent(
    name="Math Tutor",
    instructions="Answer math questions step by step.",
    model=model
)

history_tutor_agent = Agent(
    name="History Tutor",
    instructions="Answer history questions clearly with context.",
    model=model
)

# ------------------------------
# Manual triage function
# ------------------------------
# Skip guardrail entirely
async def triage_question(question: str):
    lower_question = question.lower()
    if any(word in lower_question for word in ["math", "calculate", "sum", "equation"]):
        specialist = math_tutor_agent
    else:
        specialist = history_tutor_agent

    result = await Runner.run(specialist, question)
    print("Answer:", result.final_output)


# ------------------------------
# Main async function
# ------------------------------
async def main():
    print("\n--- Homework question ---")
    await triage_question("Who was the first president of the United States?")

    print("\n--- Non-homework question ---")
    await triage_question("What is the meaning of life?")

    print("\n--- Math question ---")
    await triage_question("Calculate 12 * 15.")

if __name__ == "__main__":
    asyncio.run(main())
