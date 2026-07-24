import sys
from unittest.mock import MagicMock
# Bypass legacy Ragas import bug for Google VertexAI since we use Groq
sys.modules["langchain_community.chat_models.vertexai"] = MagicMock()

from typing import List, Dict, Any
from datasets import Dataset
from ragas import evaluate
# Import modern CamelCase classes for Ragas v0.2+
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextRecall,
    ContextPrecision
)
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import Config

class RAGEvaluator:
    def __init__(self):
        # Force Groq into JSON Mode to prevent JSONDecodeErrors during judging
        self.eval_llm = ChatGroq(
            model=Config.LLM_MODEL, 
            groq_api_key=Config.GROQ_API_KEY,
            model_kwargs={"response_format": {"type": "json_object"}}
        )
        self.eval_embeddings = HuggingFaceEmbeddings(model_name=Config.EMBEDDING_MODEL)
        
        # Instantiate the metric classes with parentheses () for Ragas v0.2+
        self.metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextRecall(),
            ContextPrecision()
        ]
        
    def evaluate_pipeline(self, eval_data: List[Dict[str, Any]]) -> Dict[str, float]:
        data_dict = {
            "question": [item["question"] for item in eval_data],
            "answer": [item["answer"] for item in eval_data],
            "contexts": [item["contexts"] for item in eval_data],
            "ground_truth": [item["ground_truth"] for item in eval_data]
        }
        
        dataset = Dataset.from_dict(data_dict)
        
        results = evaluate(
            dataset=dataset,
            metrics=self.metrics,
            llm=self.eval_llm,
            embeddings=self.eval_embeddings,
            raise_exceptions=False
        )
        
        # Convert Ragas v0.2 EvaluationResult into a standard Python dictionary of average scores!
        df = results.to_pandas()
        score_dict = df.select_dtypes(include="number").mean().to_dict()
        
        return score_dict