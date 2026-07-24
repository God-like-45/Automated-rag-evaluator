from typing import Dict, Any
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore as Qdrant
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.config import Config

ENTERPRISE_DOCS = [
    "Company X recorded a total revenue of $45.2 million in Q3 2023, representing a 14.2% year-over-year growth compared to Q3 2022.",
    "The operational expenses for Q3 2023 increased by 5% due to aggressive R&D investments in generative AI automation.",
    "According to Clause 4.2 of the Master Lease Agreement, either party may terminate the contract without penalty by providing a written 60-day notice.",
    "Immediate termination of the contract is permitted under Clause 5.1 if a party commits a material breach of confidentiality obligations.",
    "The liability cap for data breaches under the Master Services Agreement is set at two times (2x) the total contract value paid in the preceding 12 months."
]

class EnterpriseRAG:
    def __init__(self):
        # Local CPU Embeddings ($0 Cost)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL
        )
        # Groq Free Tier LLM ($0 Cost)
        self.llm = ChatGroq(
            model_name=Config.LLM_MODEL, 
            temperature=0, 
            groq_api_key=Config.GROQ_API_KEY
        )
        self.vector_store = self._initialize_vector_store()
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": Config.TOP_K})
        self.chain = self._build_chain()

    def _initialize_vector_store(self) -> Qdrant:
        docs = [Document(page_content=text) for text in ENTERPRISE_DOCS]
        return Qdrant.from_documents(
            documents=docs,
            embedding=self.embeddings,
            location=Config.QDRANT_LOCATION,
            collection_name="enterprise_kb"
        )

    def _build_chain(self):
        template = """You are a helpful domain expert assistant. Answer the user's question based ONLY on the following context:
        
        {context}
        
        Question: {question}
        
        If the context does not contain the answer, state explicitly: "I cannot answer this based on the provided context."
        Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        return prompt | self.llm | StrOutputParser()

    def query(self, question: str) -> Dict[str, Any]:
        retrieved_docs = self.retriever.invoke(question)
        context_strings = [doc.page_content for doc in retrieved_docs]
        formatted_context = "\n\n".join(context_strings)
        
        answer = self.chain.invoke({"context": formatted_context, "question": question})
        
        return {
            "question": question,
            "answer": answer,
            "contexts": context_strings
        }

rag_engine = EnterpriseRAG()