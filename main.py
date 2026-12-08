from openai import (
    OpenAI, 
    AuthenticationError, 
    PermissionDeniedError, 
    RateLimitError, 
    APITimeoutError, 
    APIConnectionError, 
    BadRequestError, 
    APIStatusError
    )
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.core.exceptions import ClientAuthenticationError

# 1. Azure connection details
endpoint = "https://geai-learning-project-resource.services.ai.azure.com/openai/v1"
deployment_name = "gpt-4.1-mini"

# Example pricing in USD per 1 million tokens
INPUT_PRICE_PER_MILLION = 0.40
OUTPUT_PRICE_PER_MILLION = 1.60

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

total_input_tokens = 0
total_output_tokens = 0

def calculate_cost(input_tokens, output_tokens):

    input_cost = (
        input_tokens / 1_000_000
    ) * INPUT_PRICE_PER_MILLION

    output_cost = (
        output_tokens / 1_000_000
    ) * OUTPUT_PRICE_PER_MILLION

    total_cost = input_cost + output_cost

    return total_cost

total_estimated_cost = 0.0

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

    response_successful = False

    try:
        # 4. Send recent messages and summary to the LLM
        response = client.responses.create(
            model=deployment_name,
            instructions=instructions,
            input=messages
        )

        # Get token usage
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        total_tokens = response.usage.total_tokens

        # Update cumulative usage
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens

        request_cost = calculate_cost(
            input_tokens,
            output_tokens
        )

        print("Estimated request cost: $", round(request_cost, 8))

        total_estimated_cost += request_cost

        print(
            "Total estimated cost: $",
            round(total_estimated_cost, 8)
        )

        print("\n--- Request Usage ---")
        print("Input tokens:", input_tokens)
        print("Output tokens:", output_tokens)
        print("Total tokens:", total_tokens)

        print("\n--- Overall Usage ---")
        print("Total input tokens:", total_input_tokens)
        print("Total output tokens:", total_output_tokens)
        print("Total tokens consumed:", total_input_tokens + total_output_tokens)

        # Extract the AI response
        ai_answer = response.output_text

        # Add the AI response to conversation history
        messages.append({
            "role": "assistant",
            "content": ai_answer
        })

        print("\nAI:", ai_answer, "\n")

        response_successful = True

    except ClientAuthenticationError:
        print("Azure authentication failed. Check your Azure login.")

    except AuthenticationError:
        print("Authentication failed. Check your credentials.")

    except PermissionDeniedError:
        print("Access denied. Check your Azure permissions.")

    except RateLimitError:
        print("Too many requests or quota exceeded. Try again later.")

    except APITimeoutError:
        print("The request timed out. Please try again.")

    except APIConnectionError:
        print("Unable to connect to Azure. Check your network.")

    except BadRequestError as error:
        print("Invalid API request:", error)

    except APIStatusError as error:
        print("API error:", error.status_code, str(error))

    # Summarize older messages when history exceeds 6
    if response_successful and len(messages) > 6:

        # Keep the latest 6 messages
        older_messages = messages[:-6]
        recent_messages = messages[-6:]

        # Convert older messages into readable text
        conversation_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in older_messages
        )

        # Ask the LLM to update the conversation summary
        try:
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

            # Track tokens used by the summary request
            summary_input_tokens = summary_response.usage.input_tokens
            summary_output_tokens = summary_response.usage.output_tokens

            total_input_tokens += summary_input_tokens
            total_output_tokens += summary_output_tokens

            summary_cost = calculate_cost(
            summary_input_tokens,
            summary_output_tokens
            )

            total_estimated_cost += summary_cost

            print(
                "Summary request cost: $",
                round(summary_cost, 8)
            )

            print(
                "Total estimated cost: $",
                round(total_estimated_cost, 8)
            )

            # Update summary
            conversation_summary = summary_response.output_text

            # Keep only recent messages in history
            messages = recent_messages

            print("\n[Conversation summary updated]")

            print("\n--- Summary Usage ---")
            print("Input tokens:", summary_input_tokens)
            print("Output tokens:", summary_output_tokens)
            print("Total tokens:", summary_input_tokens + summary_output_tokens)

            print("\n--- Overall Usage (Including Summarization) ---")
            print("Total input tokens:", total_input_tokens)
            print("Total output tokens:", total_output_tokens)
            print("Total tokens consumed:", total_input_tokens + total_output_tokens)

        except APIStatusError as error:
            print("Summary API error:", error.status_code, str(error))

        except APIConnectionError:
            print("Unable to connect while updating the conversation summary.")