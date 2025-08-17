
# Project Sanad: An AI Agent for Humanitarian Case Analysis


## 🎯 Overview

Sanad is an intelligent AI assistant designed to support charitable organizations by streamlining the analysis of humanitarian case files. This tool transforms raw, text-based case notes into structured, actionable insights through a conversational interface. Case workers can ask complex questions in natural language, and Sanad will find the relevant information, extract key data points, perform calculations, and provide accurate, data-driven answers.

## ✨ Key Features

* **Natural Language Interaction:** Ask complex questions in plain English or Arabic (e.g., "Calculate the total expenses for the Abu Yousef family" or "What is Umm Ahmed's housing situation?").
* **Intelligent Document Search:** Utilizes a `SelfQueryRetriever` to intelligently find specific cases from a knowledge base, filtering by name or ID.
* **Automated Data Extraction:** Employs powerful Pydantic schemas to reliably parse unstructured text and extract structured data like income sources and categorized expenses.
* **Reliable On-the-Fly Calculations:** Uses a dedicated, code-driven calculator tool to perform accurate mathematical computations on the extracted financial data, avoiding LLM math errors.
* **Modular Agent Architecture:** Built as an intelligent agent with a team of specialized tools, allowing it to reason and decide the best way to answer a user's request.

## 🛠️ Technology Stack

This prototype is built using a modern, efficient stack for AI application development:

* **Core Logic:** Python
* **AI Framework:** LangChain (for chaining, agents, and RAG)
* **LLM:** OpenAI's `gpt-4o-mini` (accessed via Requesty.ai gateway)
* **Vector Database:** ChromaDB (for creating a persistent, searchable knowledge base of cases)
* **User Interface:** Streamlit (for building the interactive chat application)

## 🚀 Future Improvements

The current version serves as a powerful proof of concept. The planned next steps to evolve it into a full-fledged application include:

* **Direct Data Integration:** Implement features to connect directly to live data sources like Google Sheets or allow users to upload their own Excel/CSV files, removing the need for a static `.txt` file.
* **Dockerization and Deployment:** Package the entire application—including the FastAPI backend and Streamlit frontend—into a Docker container. This will allow for easy, one-click deployment on any modern cloud platform (e.g., Render, Google Cloud Run).