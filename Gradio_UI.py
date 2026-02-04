import os
import gradio as gr
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel

# ------------------------------
# Setup
# ------------------------------
load_dotenv(".env")
api_key = os.getenv("GROQ_KEY")

client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key,
)

model = OpenAIChatCompletionsModel(
    model="openai/gpt-oss-20b",
    openai_client=client,
)

agent = Agent(
    name="Assistant",
    instructions="Reply very concisely.",
    model=model,
)

# ------------------------------
# Chat handler (Gradio 3.x)
# ------------------------------
async def chat(user_input, history, previous_response_id):
    history = history or []

    result = await Runner.run(
        agent,
        user_input,
        previous_response_id=previous_response_id,
        auto_previous_response_id=True,
    )

    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": result.final_output})
    return history, result.last_response_id


# ------------------------------
# Gradio UI
# ------------------------------
with gr.Blocks() as demo:
    chatbot = gr.Chatbot(height=500)
    msg = gr.Textbox(placeholder="Type and press Enter")
    state = gr.State(None)

    msg.submit(chat, [msg, chatbot, state], [chatbot, state])
    msg.submit(lambda: "", None, msg)


# ------------------------------
# Run
# ------------------------------
if __name__ == "__main__":
    demo.launch()
