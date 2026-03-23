from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3",
    temperature=0.7
)

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    prompt = f"You are a strict interviewer. {user_input}"

    response = llm.invoke(prompt)

    print("AI:", response.content)