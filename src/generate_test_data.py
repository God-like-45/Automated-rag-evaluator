import json
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import Config
from src.rag import ENTERPRISE_DOCS

def generate_synthetic_data():
    print("--- Starting Synthetic Golden Dataset Generation ($0 Groq Stack) ---")
    
    # 1. Initialize Groq in JSON mode
    llm = ChatGroq(
        model=Config.LLM_MODEL,
        groq_api_key=Config.GROQ_API_KEY,
        temperature=0.7,  # Slight creativity for diverse questions
        model_kwargs={"response_format": {"type": "json_object"}}
    )
    
    # 2. Define data engineering prompt
    prompt_template = """You are an expert AI data engineer. Read the following enterprise knowledge domain:
    
    {docs}
    
    Generate exactly 5 challenging factual questions and their precise ground_truth answers based strictly on the text above. 
    Format your response as a JSON object containing a single key "qa_pairs" which maps to a list of objects with "question" and "ground_truth" keys.
    """
    
    chain = ChatPromptTemplate.from_template(prompt_template) | llm | StrOutputParser()
    
    # 3. Invoke generation
    formatted_docs = "\n\n".join(ENTERPRISE_DOCS)
    print("Generating challenging Q&A pairs from enterprise documents...")
    raw_response = chain.invoke({"docs": formatted_docs})
    
    # 4. Parse and save to test_eval_dataset.json
    new_data = json.loads(raw_response).get("qa_pairs", [])
    
    dataset_path = Path(__file__).parent.parent / "tests" / "test_eval_dataset.json"
    with open(dataset_path, "r") as f:
        existing_data = json.load(f)
        
    combined_data = existing_data + new_data
    
    with open(dataset_path, "w") as f:
        json.dump(combined_data, f, indent=2)
        
    print(f"[+] Successfully generated and appended {len(new_data)} new test cases!")
    print(f"[+] Total Golden Dataset size is now: {len(combined_data)} test cases.")

if __name__ == "__main__":
    generate_synthetic_data()