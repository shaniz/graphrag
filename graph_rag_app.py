import asyncio
import sys

# Windows-specific fix for "Event loop is closed" error
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import asyncio
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.retrievers import VectorRetriever

# 1. Load Environment Variables
load_dotenv('Neo4j-6ff7b9c9-Created-2026-03-03.txt', override=True)

# Configuration from .env
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PWD = os.getenv("NEO4J_PASSWORD")
OR_KEY = os.getenv("OPENROUTER_API_KEY")
OR_URL = os.getenv("OPENROUTER_URL")

# 2. Setup Driver
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PWD))

# 3. Setup OpenRouter-powered LLM and Embeddings
# We use 'openai/gpt-4o-mini' because it's fast/cheap and uses standard formatting
llm = OpenAILLM(
    model_name="openai/gpt-4o-mini", 
    api_key=OR_KEY, 
    base_url=OR_URL
)

# NOTE: OpenRouter handles the text-embedding-3-small model via OpenAI's endpoint
embedder = OpenAIEmbeddings(
    model="openai/text-embedding-3-small", 
    api_key=OR_KEY, 
    base_url=OR_URL
)

async def setup_vector_index():
    """Ensures the vector index exists in Neo4j for the retriever to work."""
    index_query = """
    CREATE VECTOR INDEX vector_index IF NOT EXISTS
    FOR (n:__Entity__) ON (n.embedding)
    OPTIONS {indexConfig: {
      `vector.dimensions`: 1536,
      `vector.similarity_function`: 'cosine'
    }}
    """
    with driver.session() as session:
        session.run(index_query)
    print("✅ Vector index verified/created.")

async def build_and_query():
    # Ensure Index is ready
    await setup_vector_index()

    # --- STEP 1: READ LOCAL FILE ---
    try:
        with open("my_case_study2.txt", "r", encoding="utf-8") as f:
            document_text = f.read()
    except FileNotFoundError:
        print("❌ Error: my_case_study.txt not found.")
        return

    # --- STEP 2: BUILD THE GRAPH ---
    kg_builder = SimpleKGPipeline(
        driver=driver,
        llm=llm,
        embedder=embedder,
        entities=["Case", "Response", "Protocol", "Employee"],
        relations=["RESOLVED_BY", "FOLLOWS", "PART_OF"],
        from_pdf=False
    )
    
    print("🚀 Extracting entities and building graph via OpenRouter...")
    await kg_builder.run_async(text=document_text)
    print("✅ Graph built successfully!")

    # --- STEP 3: ASK A QUESTION (GraphRAG) ---
    # return_properties matches the fields typically extracted by SimpleKGPipeline
    retriever = VectorRetriever(
        driver,
        index_name="vector_index",
        embedder=embedder,
        return_properties=["id", "description"] 
    )
    
    rag = GraphRAG(llm=llm, retriever=retriever)
    
    question = "How was the IP theft case resolved?"
    print(f"\nSearching for answer to: '{question}'...")
    
    # We use search instead of run to get the simplified answer
    response = rag.search(query_text=question, response_fallback="I am sorry, but the provided case study does not contain information on how the IP theft was resolved.")
    # response = rag.search(query_text=question)

    print("-" * 30)
    print(f"QUESTION: {question}")
    print(f"ANSWER  : {response.answer}")
    print("-" * 30)

if __name__ == "__main__":
    try:
        asyncio.run(build_and_query())
    finally:
        driver.close()