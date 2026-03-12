"""
Simple GraphRAG Application using Microsoft's graphrag package (v3+).

Workflow:
  1. Initialize a local workspace directory
  2. Configure it for OpenRouter (OpenAI-compatible endpoint)
  3. Copy the input document into the workspace
  4. Build the knowledge-graph index
  5. Query the index with global search
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Windows async stability fix
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
load_dotenv("Neo4j-6ff7b9c9-Created-2026-03-03.txt", override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

COMPLETION_MODEL = "openai/gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

# Workspace that graphrag will own (index + cache + output live here)
WORKSPACE_DIR = Path("graphrag_workspace")

# The source document we want to index and query
INPUT_FILE = Path("my_case_study2.txt")

# Question to answer after indexing
QUERY = "How was the IP theft case resolved?"


# ---------------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------------
def setup_workspace() -> None:
    """Initialise the graphrag workspace and patch settings for OpenRouter."""
    from graphrag.cli.initialize import initialize_project_at

    print(f"Setting up workspace at: {WORKSPACE_DIR.resolve()}")

    initialize_project_at(
        path=WORKSPACE_DIR,
        force=True,  # overwrite if already exists
        model=COMPLETION_MODEL,
        embedding_model=EMBEDDING_MODEL,
    )

    # --- Patch .env: expose our key as GRAPHRAG_API_KEY ---
    env_file = WORKSPACE_DIR / ".env"
    env_file.write_text(f"GRAPHRAG_API_KEY={OPENROUTER_API_KEY}\n", encoding="utf-8")

    # --- Patch settings.yaml: inject OpenRouter base URL into both model blocks ---
    settings_file = WORKSPACE_DIR / "settings.yaml"
    settings_text = settings_file.read_text(encoding="utf-8")

    # Completion model block has a comment on the api_key line; embedding block does not.
    # We handle both variants so each model block gets the custom api_base.
    api_base_line = f"    api_base: {OPENROUTER_BASE_URL}\n"

    patched = settings_text.replace(
        "    api_key: ${GRAPHRAG_API_KEY} # set this in the generated .env file, or remove if managed identity\n"
        "    retry:",
        f"    api_key: ${{GRAPHRAG_API_KEY}}\n"
        f"{api_base_line}"
        "    retry:",
    ).replace(
        "    api_key: ${GRAPHRAG_API_KEY}\n"
        "    retry:",
        f"    api_key: ${{GRAPHRAG_API_KEY}}\n"
        f"{api_base_line}"
        "    retry:",
    )
    settings_file.write_text(patched, encoding="utf-8")

    # --- Copy the input document into the workspace input folder ---
    input_dir = WORKSPACE_DIR / "input"
    input_dir.mkdir(exist_ok=True)
    dest = input_dir / INPUT_FILE.name
    dest.write_text(INPUT_FILE.read_text(encoding="utf-8"), encoding="utf-8")

    print("Workspace ready.")


def load_config():
    """Load the GraphRagConfig from the workspace."""
    from graphrag.config.load_config import load_config as _load_config

    return _load_config(root_dir=WORKSPACE_DIR)


def run_indexing(config) -> None:
    """Build the knowledge-graph index from the input documents."""
    import graphrag.api as api

    print("\nBuilding index (this may take a few minutes)...")
    results = asyncio.run(
        _run_index(api, config)
    )
    errors = [r for r in results if r.errors]
    if errors:
        for r in errors:
            print(f"  [ERROR] {r.workflow}: {r.errors}")
        raise RuntimeError("Indexing finished with errors — see above.")
    print("Index built successfully.")


async def _run_index(api, config):
    return await api.build_index(config=config, verbose=True)


def run_query(config) -> str:
    """Load indexed data and run a global search query."""
    import asyncio
    import graphrag.api as api
    from graphrag.cli.query import _resolve_output_files  # internal helper

    print(f"\nQuerying: '{QUERY}'")

    dataframe_dict = _resolve_output_files(
        config=config,
        output_list=["entities", "communities", "community_reports"],
    )

    response, _ = asyncio.run(
        api.global_search(
            config=config,
            entities=dataframe_dict["entities"],
            communities=dataframe_dict["communities"],
            community_reports=dataframe_dict["community_reports"],
            community_level=None,   # auto-select
            dynamic_community_selection=False,
            response_type="single paragraph",
            query=QUERY,
        )
    )
    return response


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not INPUT_FILE.exists():
        print(f"ERROR: Input file '{INPUT_FILE}' not found.")
        sys.exit(1)

    if not OPENROUTER_API_KEY:
        print("ERROR: OPENROUTER_API_KEY not set in environment / .env file.")
        sys.exit(1)

    # Step 1 – prepare workspace
    setup_workspace()

    # Step 2 – load config (reads settings.yaml + .env)
    config = load_config()

    # Step 3 – build the graph index
    run_indexing(config)

    # Step 4 – reload config (output paths may have changed) and query
    config = load_config()
    answer = run_query(config)

    print("\n" + "=" * 50)
    print(f"QUESTION : {QUERY}")
    print(f"ANSWER   : {answer}")
    print("=" * 50)


if __name__ == "__main__":
    main()
