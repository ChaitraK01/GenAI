from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

# 1. Azure connection details
endpoint = "https://geai-learning-project-resource.services.ai.azure.com/openai/v1"
deployment_name = "gpt-4.1-mini"

# 2. Authenticate using Microsoft Entra ID
credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(credential, "https://ai.azure.com/.default")

# 3. Create the LLM client
client = OpenAI(
    base_url=endpoint,
    api_key=token_provider
)

# Store conversation history
messages = []

print("AI Chatbot started!")
print("Type 'exit' to stop the conversation.\n")

while True:
    # Get input from the user
    user_input = input("You: ")

    # Stop the chatbot when the user types exit
    if user_input.lower() == "exit":
        print("Chatbot stopped!")
        break

    # Add the user's message to history
    messages.append({
        "role": "user",
        "content": user_input
    })

    print("Messages in history:", len(messages))

    # Store recent conversation to maintain context window
    recent_messages = messages[-6:]

    # 4. Send a prompt to the LLM
    response = client.responses.create(
        model=deployment_name,
        instructions="You are a communication expert.",
        input=recent_messages
    )

    print("Input tokens:", response.usage.input_tokens)
    print("Output tokens:", response.usage.output_tokens)

    # Extract the AI response
    ai_answer = response.output_text

    # Add the AI response to conversation history
    messages.append({
        "role": "assistant",
        "content": ai_answer
    })

    print("\nAI:", ai_answer, "\n")