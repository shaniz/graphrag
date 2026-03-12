import os
import sys
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from neo4j import GraphDatabase
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.retrievers import VectorRetriever

# --- 1. WINDOWS STABILITY FIX ---
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# --- 2. CONFIGURATION ---
load_dotenv('Neo4j-6ff7b9c9-Created-2026-03-03.txt', override=True)

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USERNAME")
NEO4J_PWD = os.getenv("NEO4J_PASSWORD")
OR_KEY = os.getenv("OPENROUTER_API_KEY")
OR_URL = "https://openrouter.ai/api/v1"

# --- 3. DATABASE CONNECTION ---
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PWD))

# Setup AI Models via OpenRouter
llm = OpenAILLM(
    model_name="openai/gpt-4o-mini",
    api_key=OR_KEY,
    base_url=OR_URL
)

embedder = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OR_KEY,
    base_url=OR_URL
)


async def setup_vector_index():
    """
    Creates a vector index on 'Chunk' nodes.
    SimpleKGPipeline always embeds Chunks, making them the most reliable search target.
    """
    index_query = """
    CREATE VECTOR INDEX vector_index IF NOT EXISTS
    FOR (n:Chunk) ON (n.embedding)
    OPTIONS {indexConfig: {
      `vector.dimensions`: 1536,
      `vector.similarity_function`: 'cosine'
    }}
    """
    with driver.session() as session:
        session.run(index_query)
    print("✅ Vector index on :Chunk(embedding) is ready.")


async def build_and_query():
    # Ensure Index is ready before we start
    await setup_vector_index()

    # Step 1: Read the case study file
    file_name = "my_case_study2.txt"
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            document_text = f.read()
    except FileNotFoundError:
        print(f"❌ Error: {file_name} not found.")
        return

    # Step 2: Build the Graph
    # The pipeline creates Chunks (with embeddings) and Entities (linked to chunks)
    kg_builder = SimpleKGPipeline(
        driver=driver,
        llm=llm,
        embedder=embedder,
        entities=["Case", "Response", "Protocol", "Employee"],
        relations=["RESOLVED_BY", "FOLLOWS", "PART_OF"],
        from_pdf=False
    )

    print(f"🚀 Processing '{file_name}' via OpenRouter...")
    await kg_builder.run_async(text=document_text)
    print("✅ Graph and Chunks built successfully!")

    # Step 3: Setup Retriever
    # We target 'Chunk' nodes because they contain the text embeddings
    retriever = VectorRetriever(
        driver,
        index_name="vector_index",
        embedder=embedder,
        # return_properties is optional; if omitted, it returns all node properties
    )

    # Step 4: Generate Answer
    rag = GraphRAG(llm=llm, retriever=retriever)

    question = "How was the IP theft case resolved?"
    print(f"\nSearching for answer to: '{question}'...")

    response = rag.search(
        query_text=question,
        response_fallback="I couldn't find the resolution in the provided text."
    )

    print("\n" + "=" * 40)
    print(f"QUESTION: {question}")
    print(f"ANSWER  : {response.answer}")
    print("=" * 40)


if __name__ == "__main__":
    try:
        asyncio.run(build_and_query())
    except Exception as e:
        print(f"❌ Script failed: {e}")
    finally:
        driver.close()