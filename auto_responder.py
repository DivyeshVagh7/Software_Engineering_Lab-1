# auto_responder.py

from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

# Step 1: Load .env file and API key
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")

# Step 2: Initialize the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=google_api_key
)
parser = StrOutputParser()

# Step 3: Classification Prompt
classification_prompt = ChatPromptTemplate.from_template(
    "Classify this customer message into one of the following categories:\n"
    "- order_issue\n"
    "- refund_request\n"
    "- product_inquiry\n"
    "- general_feedback\n\n"
    "Message: {message}\nCategory:"
)

# Step 4: Reply templates for each category
reply_templates = {
    "order_issue": ChatPromptTemplate.from_template(
        "You're a helpful customer support assistant. A customer is facing an issue with their order. "
        "Message: {message}\nRespond politely and guide them."
    ),
    "refund_request": ChatPromptTemplate.from_template(
        "A customer is requesting a refund. Message: {message}\n"
        "Write a polite, informative reply explaining the next steps."
    ),
    "product_inquiry": ChatPromptTemplate.from_template(
        "A customer is asking about a product. Message: {message}\n"
        "Give them a helpful and accurate response."
    ),
    "general_feedback": ChatPromptTemplate.from_template(
        "A customer has shared general feedback. Message: {message}\n"
        "Thank them and show appreciation for their input."
    )
}

# Step 5: Classify the message
def classify_message(message):
    chain = classification_prompt | llm | parser
    raw_category = chain.invoke({"message": message}).strip().lower()

    valid_categories = ["order_issue", "refund_request", "product_inquiry", "general_feedback"]
    for category in valid_categories:
        if category in raw_category:
            return category
    return "unknown"

# Step 6: Generate a response
def generate_response(category, message):
    if category not in reply_templates:
        return "Sorry, we couldn't classify your message."
    
    prompt = reply_templates[category]
    chain = prompt | llm | parser
    response = chain.invoke({"message": message})
    return response.strip()

# Step 7: Main function

print("Customer Support Auto-Responder\n")
customer_message = input("Enter customer message: ")
    
print("\nClassifying message...")
category = classify_message(customer_message)
print(f"Detected category: {category}")
print("\nGenerating AI response...")
response = generate_response(category, customer_message)
print("\nAI Response:")
print(response)