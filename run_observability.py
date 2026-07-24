import os
import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor
from src.rag import rag_engine

def main():
    print("--- Starting Arize Phoenix Local Tracing Server ---")
    
    # 1. Force Phoenix to use a local folder in your project
    local_db_path = os.path.join(os.getcwd(), "phoenix_data")
    os.makedirs(local_db_path, exist_ok=True)
    os.environ["PHOENIX_WORKING_DIR"] = local_db_path
    
    # 2. Launch Phoenix App on port 6007 to bypass Windows port locks
    px_session = px.launch_app(port=6007, use_temp_dir=False)
    print(f"\n[+] Phoenix Tracing Dashboard URL: {px_session.url}\n")

    # 3. Instrument LangChain
    LangChainInstrumentor().instrument()

    # 4. Send test queries through the pipeline
    test_queries = [
        "What was Company X's revenue in Q3 2023?",
        "What is the liability cap for data breaches under the Master Services Agreement?",
        "What is the policy for remote work stipends?"  # Out-of-bounds context test
    ]

    print("Executing traced queries...\n")
    for idx, query in enumerate(test_queries, 1):
        print(f"[{idx}] Query: {query}")
        result = rag_engine.query(query)
        print(f"    Answer: {result['answer']}\n")

    print("=" * 60)
    print(f"Traces captured! Open {px_session.url} in your browser.")
    print("=" * 60)
    
    input("\nPress Enter to exit and stop the Phoenix server...")

if __name__ == "__main__":
    main()