import json
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')

def similarity_score(ans1, ans2):
    emb1 = model.encode([ans1])
    emb2 = model.encode([ans2])
    return cosine_similarity(emb1, emb2)[0][0]

def evaluate():
    from rag_pipeline import ask_question

    with open("data/questions.json") as f:
        data = json.load(f)

    scores = []

    for item in data:
        predicted = ask_question(item["question"])
        expected = item["answer"]

        score = similarity_score(predicted, expected)
        scores.append(score)

        print("\nQ:", item["question"])
        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Score:", round(score, 2))

    print("\nAverage Score:", sum(scores)/len(scores))

if __name__ == "__main__":
    evaluate()
