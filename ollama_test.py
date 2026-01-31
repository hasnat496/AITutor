import os
from openai import OpenAI

# Configure the OpenAI client to connect to the local Ollama server
# The default URL is http://localhost:11434/v1
# The api_key parameter is required by the client but ignored by Ollama.
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama', 
)

# Specify the local model you want to use (must be pulled in Ollama)
OLLAMA_MODEL = 'qwen3:4b' 

# Use the client just like you would with the standard OpenAI API
try:
    response = client.chat.completions.create(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain the benefit of running local LLMs in one sentence."}
        ],
        stream=True # Use streaming for a better user experience
    )

    # Print the response chunks as they arrive
    for chunk in response:
        if chunk.choices[0].delta.content is not None:
            print(chunk.choices[0].delta.content, end="", flush=True)

except Exception as e:
    print(f"An error occurred: {e}")