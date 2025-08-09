# smart_email_assistant_gemini.py

from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

#  Load API Key

load_dotenv()  
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("API key not found. Please add GOOGLE_API_KEY to your .env file.")

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

# Classification Prompt

classification_prompt = PromptTemplate(
    input_variables=["email"],
    template="""
You are an assistant that classifies employee emails into one of these categories:
- leave_request
- salary_query
- job_opening
- policy_feedback

Classify the following email into exactly one category (just return the category name):

Email:
{email}
"""
)

classification_chain = classification_prompt | llm

# Response Templates for Each Category

response_prompts = {
    "leave_request": PromptTemplate(
        input_variables=["email"],
        template="""
You are an HR assistant and your name is Vagh Divyesh. An employee has sent a leave request. Write a polite,
professional reply confirming that the leave request has been received and will be processed.
Mention any further steps if needed.

Employee's email:
{email}
"""
    ),
    "salary_query": PromptTemplate(
        input_variables=["email"],
        template="""
You are an HR assistant and your name is Vagh Divyesh. An employee has a question about their salary.
Write a clear, professional response acknowledging their query and explaining
when and how they can expect an answer.

Employee's email:
{email}
"""
    ),
    "job_opening": PromptTemplate(
        input_variables=["email"],
        template="""
You are an HR assistant and your name is Vagh Divyesh. An employee is asking about job openings or internal positions.
Write a friendly reply providing relevant information about current openings and how to apply.

Employee's email:
{email}
"""
    ),
    "policy_feedback": PromptTemplate(
        input_variables=["email"],
        template="""
You are an HR assistant and your name is Vagh Divyesh. An employee has given feedback about company policies.
Write a professional response thanking them for their feedback and explaining how it will be considered.

Employee's email:
{email}
"""
    )
}


# Function to Process Emails

def process_email(email_text):
    # Classify the email
    category_result = classification_chain.invoke({"email": email_text})
    category = category_result.content.strip().lower()

    # Generate response using correct template
    if category in response_prompts:
        response_chain = response_prompts[category] | llm
        reply_result = response_chain.invoke({"email": email_text})
        reply = reply_result.content
    else:
        reply = "Sorry, I could not classify your request. Please contact HR directly."

    return category, reply


#  Test with Examples

examples = {
    "leave_request": "Hi HR, I would like to apply for 3 days of casual leave from 14th to 16th August.",
    "salary_query": "Hello, I noticed a difference in my last salary credit. Could you clarify the deductions?",
    "job_opening": "Hi, are there any internal job openings for project managers this quarter?",
    "policy_feedback": "I think our work-from-home policy could be more flexible to help employees maintain work-life balance."
}

for category, email in examples.items():
    print("=" * 50)
    print(f"Input Email:\n{email}\n")
    cat, reply = process_email(email)
    print(f"Classified Category: {cat}")
    print(f"Auto-Reply:\n{reply}")
