import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Load exactly the file you have
load_dotenv('Neo4j-6ff7b9c9-Created-2026-03-03.txt') 

uri = os.getenv("NEO4J_URI")
user = os.getenv("NEO4J_USERNAME")
pwd = os.getenv("NEO4J_PASSWORD")

print(f"Attempting to connect to: {uri}")

try:
    with GraphDatabase.driver(uri, auth=(user, pwd)) as driver:
        driver.verify_connectivity()
    print("✅ SUCCESS: Connection and Authentication verified!")
except Exception as e:
    print(f"❌ AUTH FAILURE: {e}")