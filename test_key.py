import os
from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()

api_key = os.getenv("GROQ_KEY")

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=api_key
)

response = client.responses.create(
  model="openai/gpt-oss-20b",
  input="2+2=?",
  store=False,
)

print(response.output_text)
