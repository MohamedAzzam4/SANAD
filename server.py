# sanad_server.py

import os
import shutil
from typing import List, Optional, Dict
from enum import Enum

# --- Library Imports ---
from dotenv import load_dotenv
from fastapi import FastAPI
from langserve import add_routes
import uvicorn

from langchain_core.documents import Document
from langchain.prompts import ChatPromptTemplate, PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma

from langchain.agents import Tool, AgentExecutor, create_tool_calling_agent
from langchain.chains.query_constructor.base import AttributeInfo
from langchain.retrievers.self_query.base import SelfQueryRetriever

# --- 1. SETUP: Load Environment Variables ---
load_dotenv()

# --- 2. DATA PREPARATION: Define Schemas ---
class Period(str, Enum):
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"

class FoodDetails(BaseModel):
    amount: int = Field(description="The numeric amount of money spent on food.")
    frequency: Period = Field(description="How often the amount is spent. Must be 'monthly' or 'weekly' or 'daily'.")

class Expenses(BaseModel):
    food: Optional[FoodDetails] = Field(description="Details about food expenses.")
    rent: int = Field(default=0, description="The amount for monthly rent.")
    gas: int = Field(default=0, description="The amount of gas monthly.")
    water: int = Field(default=0, description="The amount of water monthly.")
    electricity: int = Field(default=0, description="The amount of electricity monthly.")
    transport: int = Field(default=0, description="The amount of transportation monthly.")
    medic: int = Field(default=0, description="The amount of medicine monthly.")
    others: Dict[str, int] = Field(default={}, description="A dictionary for any other expenses not listed above.")

# --- 3. CORE COMPONENTS (LLM, Embeddings) ---
llm = ChatOpenAI(
    openai_api_key=os.environ.get("REQUESTY_API_KEY"),
    openai_api_base="https://router.requesty.ai/v1",
    model="openai/gpt-4o-mini",
    temperature=0
)
embeddings = OpenAIEmbeddings(
    openai_api_base="https://router.requesty.ai/v1",
    openai_api_key=os.environ.get("REQUESTY_API_KEY"),
    model="openai/text-embedding-3-small"
)

# --- 4. INDEXING: Create or Load the Vector Store ---
DB_DIRECTORY = "db_sanad_final"
if not os.path.exists(DB_DIRECTORY):
    print("--- Creating New Vector Store ---")
    loader = TextLoader("case_123.txt", encoding="utf-8")
    documents = loader.load()
    lines = documents[0].page_content.splitlines()
    lines = [line for line in lines if line.strip()]
    final_chunks = [
        Document(page_content=line, metadata={"case_id": i + 1}) # Use integer IDs
        for i, line in enumerate(lines)
    ]
    vector_store = Chroma.from_documents(
        documents=final_chunks,
        embedding=embeddings,
        persist_directory=DB_DIRECTORY
    )
else:
    print("--- Loading Existing Vector Store ---")
    vector_store = Chroma(persist_directory=DB_DIRECTORY, embedding_function=embeddings)

print("Vector Store is ready.")

# --- 5. TOOLS PREPARATION ---

# -- Retriever and Retriever Tool --
metadata_field_info = [
    AttributeInfo(name="case_id", description="The unique ID number for a humanitarian case, starting from 1.", type="integer")
]
document_content_description = "A paragraph containing the full details of a single humanitarian case."
retriever = SelfQueryRetriever.from_llm(llm, vector_store, document_content_description, metadata_field_info, verbose=True)

def get_case_details(query: str) -> str:
    """Gets the full text details for a specific humanitarian case. Use this to find the context before performing other actions. The input should be a case name or ID."""
    retrieved_docs = retriever.invoke(query)
    if not retrieved_docs: return "No case found for that query."
    return "\n---\n".join([doc.page_content for doc in retrieved_docs])

retriever_tool = Tool(
    name="get_humanitarian_case_details",
    func=get_case_details,
    description="Use this tool first to get the detailed text of a specific humanitarian case by their name or ID."
)

# -- Calculator and Extractor Tool --
parser_expenses = PydanticOutputParser(pydantic_object=Expenses)
prompt_expenses = PromptTemplate(
    template="Analyze the expenses in the following text.\n{format_instructions}\nCase Text:\n{hum_case}",
    input_variables=["hum_case"],
    partial_variables={"format_instructions": parser_expenses.get_format_instructions()},
)
expenses_extractor_chain = prompt_expenses | llm | parser_expenses

def calculate_total_expenses(case_text: str) -> str:
    """Calculates the total expenses from a given case text. The input to this tool MUST be the full text of a single case, which you can get from the 'get_humanitarian_case_details' tool."""
    try:
        expenses_obj = expenses_extractor_chain.invoke({"hum_case": case_text})
        total = sum([
            expenses_obj.rent, expenses_obj.gas, expenses_obj.water,
            expenses_obj.electricity, expenses_obj.transport, expenses_obj.medic,
            expenses_obj.food.amount if expenses_obj.food else 0,
            sum(expenses_obj.others.values()) if expenses_obj.others else 0
        ])
        return f"The total calculated expenses are: {total} EGP."
    except Exception as e:
        return f"Error extracting or calculating expenses: {e}"

calculate_expenses_tool = Tool(
    name="calculate_total_expenses",
    func=calculate_total_expenses,
    description="Use this tool to calculate the total expenses from the detailed text of a case. The input to this tool must be the full text output from the 'get_humanitarian_case_details' tool."
)

# --- 6. AGENT CREATION ---
tools = [retriever_tool, calculate_expenses_tool]
# Create a custom prompt to give "Sanad" its personality
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are 'Sanad', a professional and friendly AI assistant for the 'Life Makers' charity. You help case workers by analyzing humanitarian cases. Always respond in Arabic."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

class AgentInput(BaseModel):
    input: str

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- THE FIX ---
# Create a new version of the agent with the explicit input type
agent_with_types = agent_executor.with_types(input_type=AgentInput)

# --- 7. API SERVER (FastAPI & LangServe) ---
app = FastAPI(
    title="Sanad Agent Server",
    version="1.0",
    description="An API server for the Sanad humanitarian case analysis agent."
)


add_routes(
    app,
    agent_with_types,
    path="/sanad-agent",
)

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)