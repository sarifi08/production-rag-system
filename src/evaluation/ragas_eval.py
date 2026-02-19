"""
Evaluation Framework for RAG System using RAGAS.

Evaluates:
- Faithfulness: How grounded the answer is in the context
- Answer Relevancy: How relevant the answer is to the question
- Context Precision: How precise the retrieved context is
- Context Recall: How much of the ground truth is in the context
"""
from typing import List, Dict, Any
import pandas as pd
from dataclasses import dataclass

# Note: ragas requires specific version compatibility
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    )
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("⚠️  RAGAS not available. Install with: pip install ragas")


@dataclass
class EvaluationDataset:
    """Dataset for RAG evaluation."""
    questions: List[str]
    ground_truths: List[str]
    contexts: List[List[str]]  # Retrieved contexts for each question
    answers: List[str]  # Generated answers


class RAGEvaluator:
    """Evaluate RAG system performance."""
    
    def __init__(self):
        if not RAGAS_AVAILABLE:
            raise ImportError("RAGAS is required for evaluation")
        
        self.metrics = [
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ]
    
    def evaluate(
        self,
        dataset: EvaluationDataset
    ) -> Dict[str, float]:
        """
        Evaluate RAG system using RAGAS metrics.
        
        Args:
            dataset: Evaluation dataset with questions, answers, contexts, and ground truths
            
        Returns:
            Dictionary of metric scores
        """
        # Create evaluation dataset
        eval_data = {
            "question": dataset.questions,
            "answer": dataset.answers,
            "contexts": dataset.contexts,
            "ground_truth": dataset.ground_truths
        }
        
        # Run evaluation
        results = evaluate(
            dataset=eval_data,
            metrics=self.metrics
        )
        
        return results
    
    def evaluate_pipeline(
        self,
        pipeline,
        test_cases: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Evaluate a RAG pipeline on test cases.
        
        Args:
            pipeline: ProductionRAGPipeline instance
            test_cases: List of dicts with 'question' and 'ground_truth'
            
        Returns:
            DataFrame with results
        """
        questions = []
        ground_truths = []
        contexts = []
        answers = []
        
        print(f"Evaluating {len(test_cases)} test cases...")
        
        for i, test_case in enumerate(test_cases, 1):
            question = test_case["question"]
            ground_truth = test_case["ground_truth"]
            
            print(f"  [{i}/{len(test_cases)}] {question[:50]}...")
            
            # Get pipeline response
            result = pipeline.query(
                question=question,
                return_sources=True
            )
            
            # Extract data
            questions.append(question)
            ground_truths.append(ground_truth)
            answers.append(result["answer"])
            
            # Extract context from sources
            if result.get("sources"):
                context_list = [
                    source["content"]
                    for source in result["sources"]
                ]
                contexts.append(context_list)
            else:
                contexts.append([])
        
        # Create dataset
        dataset = EvaluationDataset(
            questions=questions,
            ground_truths=ground_truths,
            contexts=contexts,
            answers=answers
        )
        
        # Evaluate
        print("\nRunning RAGAS evaluation...")
        scores = self.evaluate(dataset)
        
        # Create results dataframe
        results_df = pd.DataFrame({
            "question": questions,
            "answer": answers,
            "ground_truth": ground_truths,
            "num_contexts": [len(c) for c in contexts]
        })
        
        # Add metric scores
        for metric_name, score in scores.items():
            results_df[metric_name] = score
        
        return results_df


# Simple custom evaluator without RAGAS dependency
class SimpleEvaluator:
    """Simple evaluation metrics without external dependencies."""
    
    @staticmethod
    def answer_length(answer: str) -> int:
        """Count tokens in answer."""
        return len(answer.split())
    
    @staticmethod
    def context_overlap(answer: str, contexts: List[str]) -> float:
        """
        Calculate what percentage of answer words appear in context.
        Simple proxy for faithfulness.
        """
        answer_words = set(answer.lower().split())
        context_words = set()
        for context in contexts:
            context_words.update(context.lower().split())
        
        if not answer_words:
            return 0.0
        
        overlap = len(answer_words & context_words)
        return overlap / len(answer_words)
    
    @staticmethod
    def semantic_similarity_simple(text1: str, text2: str) -> float:
        """
        Simple word overlap similarity.
        For production, use proper embeddings.
        """
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def evaluate_simple(
        self,
        pipeline,
        test_cases: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Run simple evaluation without RAGAS.
        
        Args:
            pipeline: RAG pipeline instance
            test_cases: List of test cases with 'question' and 'ground_truth'
            
        Returns:
            DataFrame with results
        """
        results = []
        
        for i, test_case in enumerate(test_cases, 1):
            question = test_case["question"]
            ground_truth = test_case["ground_truth"]
            
            print(f"  [{i}/{len(test_cases)}] {question[:50]}...")
            
            # Query pipeline
            result = pipeline.query(
                question=question,
                return_sources=True
            )
            
            answer = result["answer"]
            contexts = [
                s["content"]
                for s in result.get("sources", [])
            ]
            
            # Calculate metrics
            metrics = {
                "question": question,
                "answer": answer,
                "ground_truth": ground_truth,
                "answer_length": self.answer_length(answer),
                "context_overlap": self.context_overlap(answer, contexts),
                "similarity_to_ground_truth": self.semantic_similarity_simple(
                    answer, ground_truth
                ),
                "num_sources": len(contexts),
                "latency_ms": result["latency_ms"],
                "cost_usd": result["total_cost"]
            }
            
            results.append(metrics)
        
        return pd.DataFrame(results)


# Example test cases
EXAMPLE_TEST_CASES = [
    {
        "question": "What is Retrieval-Augmented Generation?",
        "ground_truth": "RAG is a technique that combines large language models with "
                       "retrieval from external knowledge sources to improve accuracy "
                       "and reduce hallucinations."
    },
    {
        "question": "What are the key applications of AI?",
        "ground_truth": "Key AI applications include natural language processing, "
                       "computer vision, robotics, and expert systems."
    },
    {
        "question": "How does RAG address hallucination in LLMs?",
        "ground_truth": "RAG grounds responses in retrieved factual content from "
                       "external sources, reducing the model's tendency to generate "
                       "plausible but incorrect information."
    }
]


def run_evaluation_example():
    """Example of running evaluation."""
    from src.rag_pipeline import ProductionRAGPipeline
    
    print("=" * 60)
    print("📊 RAG System Evaluation")
    print("=" * 60)
    print()
    
    # Initialize pipeline
    print("Initializing pipeline...")
    pipeline = ProductionRAGPipeline()
    
    # Make sure documents are indexed
    print("Ensuring documents are indexed...")
    pipeline.ingest_documents("data/raw")
    
    # Run evaluation
    print("\nRunning evaluation with simple metrics...")
    evaluator = SimpleEvaluator()
    
    results_df = evaluator.evaluate_simple(
        pipeline=pipeline,
        test_cases=EXAMPLE_TEST_CASES
    )
    
    # Display results
    print("\n" + "=" * 60)
    print("📈 Evaluation Results")
    print("=" * 60)
    print()
    
    # Summary statistics
    print("Summary Statistics:")
    print(f"  Average Answer Length: {results_df['answer_length'].mean():.1f} words")
    print(f"  Average Context Overlap: {results_df['context_overlap'].mean():.2%}")
    print(f"  Average Similarity to Ground Truth: {results_df['similarity_to_ground_truth'].mean():.2%}")
    print(f"  Average Latency: {results_df['latency_ms'].mean():.0f}ms")
    print(f"  Average Cost: ${results_df['cost_usd'].mean():.4f}")
    print()
    
    # Detailed results
    print("Detailed Results:")
    print(results_df[['question', 'answer_length', 'context_overlap', 'similarity_to_ground_truth']].to_string())
    
    # Save results
    output_file = "evaluation_results.csv"
    results_df.to_csv(output_file, index=False)
    print(f"\n✅ Results saved to {output_file}")
    
    return results_df


if __name__ == "__main__":
    if RAGAS_AVAILABLE:
        print("✅ RAGAS is available")
        print("Use RAGEvaluator for comprehensive evaluation")
    else:
        print("ℹ️  RAGAS not available")
        print("Using SimpleEvaluator for basic metrics")
    
    print("\nTo run evaluation:")
    print("  python -c 'from src.evaluation.ragas_eval import run_evaluation_example; run_evaluation_example()'")
