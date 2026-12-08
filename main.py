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

# Store summary of older conversations
conversation_summary = ""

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

    # Include older conversation summary in instructions
    instructions = """
    You are a helpful Python tutor.
    Explain concepts using simple English.
    """

    if conversation_summary:
        instructions += f"""

        Here is a summary of the earlier conversation:
        {conversation_summary}

        Use this information when answering the user's questions.
        """

    print("Messages in history:", len(messages))

    # 4. Send recent messages and summary to the LLM
    response = client.responses.create(
        model=deployment_name,
        instructions=instructions,
        input=messages
    )

    # Extract the AI response
    ai_answer = response.output_text

    # Add the AI response to conversation history
    messages.append({
        "role": "assistant",
        "content": ai_answer
    })

    print("\nAI:", ai_answer, "\n")

    # Summarize older messages when history exceeds 6
    if len(messages) > 6:

        # Keep the latest 6 messages
        older_messages = messages[:-6]
        recent_messages = messages[-6:]

        # Convert older messages into readable text
        conversation_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in older_messages
        )

        # Ask the LLM to update the conversation summary
        summary_response = client.responses.create(
            model=deployment_name,
            instructions="""
            You are a conversation summarizer.
            Create a concise summary of the conversation.
            Preserve important user details, preferences,
            learning goals, decisions and relevant context.
            Do not invent information.
            Combine the previous summary with the new messages.
            """,
            input=f"""
            Previous summary:
            {conversation_summary or "No previous summary."}

            New older messages:
            {conversation_text}

            Create an updated summary.
            """
        )

        # Update summary
        conversation_summary = summary_response.output_text

        # Keep only recent messages in history
        messages = recent_messages

        print("\n[Conversation summary updated]")