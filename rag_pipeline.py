"""
Clinical Trials RAG Pipeline
Core RAG implementation using LangChain + ChromaDB
Author: Utsav Sharma
"""

import os
from typing import List, Optional
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain.schema import Document

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# PROMPT TEMPLATE
# ─────────────────────────────────────────────

CLINICAL_TRIALS_PROMPT = PromptTemplate(
    template="""You are an expert in clinical trials data analysis.
Use the following retrieved context to answer the question accurately.
If the answer is not contained in the context, say "I don't have enough 
information in the provided documents to answer this question."

Always cite which document/section your answer comes from.

Context:
{context}

Question: {question}

Answer:""",
    input_variables=["context", "question"],
)


# ─────────────────────────────────────────────
# DOCUMENT LOADER
# ─────────────────────────────────────────────

class ClinicalTrialsLoader:
    """Loads clinical trial documents from various formats."""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)

    def load_documents(self) -> List[Document]:
        """Load all documents from the data directory."""
        documents = []

        # Load PDFs
        pdf_loader = DirectoryLoader(
            str(self.data_dir),
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True,
        )
        # Load text files
        txt_loader = DirectoryLoader(
            str(self.data_dir),
            glob="**/*.txt",
            loader_cls=TextLoader,
            show_progress=True,
        )

        try:
            documents.extend(pdf_loader.load())
            logger.info(f"Loaded PDF documents")
        except Exception as e:
            logger.warning(f"No PDFs found or error loading: {e}")

        try:
            documents.extend(txt_loader.load())
            logger.info(f"Loaded text documents")
        except Exception as e:
            logger.warning(f"No text files found or error loading: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def load_sample_data(self) -> List[Document]:
        """Load sample clinical trials data for demo purposes."""
        sample_texts = [
            {
                "content": """
                CLINICAL TRIAL PROTOCOL - NCT001234
                Study Title: Phase III Randomized Controlled Trial of Drug X vs Placebo
                for Treatment of Type 2 Diabetes

                PRIMARY OBJECTIVE:
                To evaluate the efficacy of Drug X (100mg daily) compared to placebo 
                in reducing HbA1c levels in adults with Type 2 Diabetes over 24 weeks.

                ELIGIBILITY CRITERIA:
                - Age 18-75 years
                - Diagnosed with Type 2 Diabetes for at least 6 months
                - HbA1c between 7.5% and 11.0%
                - BMI 25-40 kg/m²
                - No prior use of insulin therapy

                STUDY DESIGN:
                Double-blind, placebo-controlled, parallel-group study
                Sample Size: 450 patients (225 per arm)
                Duration: 24 weeks treatment + 4 weeks follow-up

                PRIMARY ENDPOINT:
                Change from baseline in HbA1c at Week 24

                RESULTS SUMMARY:
                Drug X demonstrated statistically significant reduction in HbA1c
                Mean reduction: -1.8% (Drug X) vs -0.3% (Placebo), p<0.001
                Adverse events: Nausea (12%), Headache (8%) - mostly mild/moderate
                """,
                "source": "NCT001234_Protocol.txt",
                "trial_id": "NCT001234",
                "phase": "Phase III",
            },
            {
                "content": """
                CLINICAL TRIAL REPORT - NCT005678
                Study Title: Phase II Study of Immunotherapy Combination in 
                Advanced Non-Small Cell Lung Cancer (NSCLC)

                BACKGROUND:
                Advanced NSCLC remains a major unmet medical need with 5-year 
                survival rates below 20% for stage IV disease.

                TREATMENT ARMS:
                Arm A: Pembrolizumab 200mg Q3W + Chemotherapy
                Arm B: Pembrolizumab 200mg Q3W monotherapy
                Arm C: Chemotherapy alone (control)

                PATIENT POPULATION:
                - Histologically confirmed advanced NSCLC
                - ECOG performance status 0-1  
                - No prior systemic therapy for advanced disease
                - PD-L1 expression: any level

                EFFICACY RESULTS:
                Overall Response Rate (ORR):
                - Arm A: 57.9% (95% CI: 48.8-66.7)
                - Arm B: 44.8% (95% CI: 35.8-54.0)
                - Arm C: 18.9% (95% CI: 13.2-25.9)

                Median Progression-Free Survival (PFS):
                - Arm A: 9.0 months
                - Arm B: 5.9 months
                - Arm C: 4.8 months

                SAFETY PROFILE:
                Grade 3-4 treatment-related adverse events:
                - Arm A: 67.2%
                - Arm B: 27.3%
                - Arm C: 65.8%
                """,
                "source": "NCT005678_Report.txt",
                "trial_id": "NCT005678",
                "phase": "Phase II",
            },
            {
                "content": """
                SYSTEMATIC REVIEW: Endpoints in Cardiovascular Clinical Trials

                INTRODUCTION:
                Cardiovascular disease (CVD) remains the leading cause of mortality 
                globally. Clinical trial endpoint selection is critical to demonstrate 
                treatment benefit.

                MAJOR ADVERSE CARDIOVASCULAR EVENTS (MACE):
                The composite MACE endpoint typically includes:
                1. Cardiovascular death
                2. Non-fatal myocardial infarction (MI)
                3. Non-fatal stroke

                Some trials use 4-point MACE adding:
                4. Hospitalization for unstable angina

                KEY CONSIDERATIONS FOR ENDPOINT SELECTION:
                - Primary endpoint should reflect clinically meaningful benefit
                - Power calculations must account for expected event rates
                - Time-to-event analysis (Kaplan-Meier) is standard
                - Non-inferiority vs superiority design implications

                REGULATORY GUIDANCE:
                FDA requires demonstration of CV safety for all new diabetes medications.
                EMA guidance recommends MACE as primary endpoint for CV outcome trials.

                STATISTICAL APPROACHES:
                - Log-rank test for comparing survival curves
                - Cox proportional hazards model for hazard ratios
                - Pre-specified subgroup analyses should be limited
                """,
                "source": "CV_Endpoints_Review.txt",
                "trial_id": "REVIEW_001",
                "phase": "Systematic Review",
            },
        ]

        documents = []
        for item in sample_texts:
            doc = Document(
                page_content=item["content"],
                metadata={
                    "source": item["source"],
                    "trial_id": item["trial_id"],
                    "phase": item["phase"],
                },
            )
            documents.append(doc)

        logger.info(f"Loaded {len(documents)} sample documents")
        return documents


# ─────────────────────────────────────────────
# TEXT SPLITTER
# ─────────────────────────────────────────────

class ClinicalTrialsSplitter:
    """
    Splits clinical trial documents with domain-aware chunking.
    
    Key insight: Clinical trial docs have natural section breaks.
    We preserve these by using larger chunks with overlap.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",  # Paragraph breaks first
                "\n",    # Then line breaks
                ". ",    # Then sentences
                " ",     # Then words
            ],
            length_function=len,
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        chunks = self.splitter.split_documents(documents)
        logger.info(
            f"Split {len(documents)} documents into {len(chunks)} chunks "
            f"(avg size: {sum(len(c.page_content) for c in chunks)//len(chunks)} chars)"
        )
        return chunks


# ─────────────────────────────────────────────
# VECTOR STORE
# ─────────────────────────────────────────────

class VectorStoreManager:
    """
    Manages ChromaDB vector store with HuggingFace embeddings.
    
    Uses 'sentence-transformers/all-MiniLM-L6-v2' by default —
    a lightweight but powerful model for semantic search.
    Swap for 'BAAI/bge-large-en-v1.5' for better accuracy at higher cost.
    """

    def __init__(
        self,
        persist_directory: str = "chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        collection_name: str = "clinical_trials",
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def create_vectorstore(self, chunks: List[Document]) -> Chroma:
        """Create a new vector store from document chunks."""
        logger.info(f"Creating vector store with {len(chunks)} chunks...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )
        logger.info(f"Vector store created at: {self.persist_directory}")
        return vectorstore

    def load_vectorstore(self) -> Chroma:
        """Load an existing vector store from disk."""
        logger.info(f"Loading existing vector store from: {self.persist_directory}")
        return Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name=self.collection_name,
        )

    def vectorstore_exists(self) -> bool:
        return Path(self.persist_directory).exists()


# ─────────────────────────────────────────────
# RAG PIPELINE
# ─────────────────────────────────────────────

class ClinicalTrialsRAG:
    """
    Main RAG Pipeline for Clinical Trials Q&A.
    
    Architecture:
    Documents → Chunking → Embeddings → ChromaDB
                                              ↓
    Query → Embedding → Similarity Search → LLM → Answer
    """

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0,
        k_retrievals: int = 4,
        use_sample_data: bool = False,
    ):
        self.use_sample_data = use_sample_data
        self.k_retrievals = k_retrievals

        # LLM
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY env variable "
                "or pass openai_api_key parameter."
            )

        self.llm = ChatOpenAI(
            model_name=model_name,
            temperature=temperature,
            openai_api_key=api_key,
        )

        # Components
        self.loader = ClinicalTrialsLoader()
        self.splitter = ClinicalTrialsSplitter()
        self.vs_manager = VectorStoreManager()
        self.vectorstore = None
        self.qa_chain = None

    def ingest(self, force_reload: bool = False):
        """
        Ingest documents into the vector store.
        Skips ingestion if vector store already exists (unless force_reload=True).
        """
        if self.vs_manager.vectorstore_exists() and not force_reload:
            logger.info("Vector store already exists. Loading existing store.")
            self.vectorstore = self.vs_manager.load_vectorstore()
        else:
            # Load documents
            if self.use_sample_data:
                documents = self.loader.load_sample_data()
            else:
                documents = self.loader.load_documents()

            if not documents:
                raise ValueError(
                    "No documents found. Add files to the 'data/' directory "
                    "or set use_sample_data=True for demo."
                )

            # Split into chunks
            chunks = self.splitter.split_documents(documents)

            # Create vector store
            self.vectorstore = self.vs_manager.create_vectorstore(chunks)

        # Build QA chain
        self._build_chain()
        logger.info("RAG pipeline ready!")

    def _build_chain(self):
        """Build the RetrievalQA chain."""
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.k_retrievals},
        )

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": CLINICAL_TRIALS_PROMPT},
        )

    def query(self, question: str) -> dict:
        """
        Query the RAG pipeline.
        
        Returns:
            dict with 'answer', 'sources', and 'source_documents'
        """
        if not self.qa_chain:
            raise RuntimeError("Pipeline not initialized. Call ingest() first.")

        logger.info(f"Processing query: {question}")
        result = self.qa_chain({"query": question})

        # Extract source info
        sources = list(set([
            doc.metadata.get("source", "Unknown")
            for doc in result["source_documents"]
        ]))

        return {
            "answer": result["result"],
            "sources": sources,
            "source_documents": result["source_documents"],
        }

    def query_with_scores(self, question: str, k: int = 4) -> List[tuple]:
        """Return documents with relevance scores for evaluation/debugging."""
        if not self.vectorstore:
            raise RuntimeError("Pipeline not initialized. Call ingest() first.")
        return self.vectorstore.similarity_search_with_score(question, k=k)
