import requests
import csv

API_URL = "http://localhost:8000/ask"
OUTPUT_CSV = "results.csv"


QUESTIONS = [
    "What is the subject matter of Regulation (EU) 2023/1230?",
    "Which directives does Regulation (EU) 2023/1230 repeal?",
    "What products are excluded from the scope of Regulation (EU) 2023/1230?",
    "What are the definitions of 'machinery' in Regulation (EU) 2023/1230?",
    "What is a 'substantial modification' according to Regulation (EU) 2023/1230?",
    "What are the obligations of manufacturers under Regulation (EU) 2023/1230?",
    "How can the list of high-risk machinery in Annex I be amended?",
    "What requirements apply to instructions for use in digital format under Regulation (EU) 2023/1230?"
]

def run_query(question, k=5, mode="baseline"):
    payload = {"q": question, "k": k, "mode": mode}
    try:
        response = requests.post(API_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        answer = data.get("answer", None)
        contexts = data.get("contexts", [])
        scores = [ctx.get("score", 0.0) for ctx in contexts]
        return answer, scores
    except requests.RequestException as e:
        print(f"Error querying {mode} for '{question}': {e}")
        return None, []

def main():

    results = []
    for question in QUESTIONS:

        baseline_answer, baseline_scores = run_query(question, k=5, mode="baseline")
        reranker_answer, reranker_scores = run_query(question, k=5, mode="reranker")

        results.append({
            "Question": question,
            "Baseline Answer": baseline_answer if baseline_answer else "No answer",
            "Baseline Scores": ", ".join(f"{s:.4f}" for s in baseline_scores),
            "Reranker Answer": reranker_answer if reranker_answer else "No answer",
            "Reranker Scores": ", ".join(f"{s:.4f}" for s in reranker_scores)
        })
    

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Question", "Baseline Answer", "Baseline Scores", "Reranker Answer", "Reranker Scores"])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()