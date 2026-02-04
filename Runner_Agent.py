from agents import Agent, Runner
from dotenv import load_dotenv
import os
from openai import AsyncOpenAI
import asyncio

load_dotenv(".env")
api_key = os.getenv("GROQ_KEY")

client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key
)

# ------------------------------
# Model wrapper
# ------------------------------
from agents import OpenAIChatCompletionsModel

Mmodel = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=client,
)


async def main():
    agent = Agent(name="Assistant", instructions="Reply very concisely.", model = Mmodel) 
    previous_response_id = None

    while True:
        user_input = input("You: ")

        # Setting auto_previous_response_id=True enables response chaining automatically
        # for the first turn, even when there's no actual previous response ID yet.
        result = await Runner.run(
            agent,
            user_input,
            previous_response_id=previous_response_id,
            auto_previous_response_id=True,
        )
        previous_response_id = result.last_response_id
        print(f"Assistant: {result.final_output}")

if __name__ == "__main__":
    asyncio.run(main())