from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage

# Store conversation manually
chat_history = []

llm = ChatOllama(model="llama3", temperature=0.7)

print("Chatbot started! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    # Add user message
    chat_history.append(HumanMessage(content=user_input))

    # Send full history
    response = llm.invoke(chat_history)

    # Add AI response
    chat_history.append(AIMessage(content=response.content))

    print("AI:", response.content)