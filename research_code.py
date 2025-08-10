# hallucination_analysis.py

from sentence_transformers import SentenceTransformer, util
import numpy as np
import math

#load the model 
model = SentenceTransformer('all-MiniLM-L6-v2')

#hallucination classificaiton
def compute_similarity(response, reference):
    embeddings = model.encode([response, reference], convert_to_tensor=True)
    similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
    return similarity

def classify_severity(similarity):
    if similarity > 0.8:
        return "No Hallucination"
    elif similarity > 0.6:
        return "Mild Hallucination"
    else:
        return "Strong Hallucination"

#confidence score
def estimate_confidence(temperature):
    return 1 - temperature

#trust decay models, base model
def base_trust_decay(T0, hallucinations, alpha=0.1):
    decay_sum = sum(h['severity'] * h['confidence'] for h in hallucinations)
    Tn = T0 * math.exp(-alpha * decay_sum)
    return Tn

#trust decay models, expanded model, testing
def expanded_trust_decay(T0, hallucinations, alpha=0.1, gamma=0.5):
    decay_sum = 0
    for h in hallucinations:
        s = h['severity']
        c = h['confidence']
        W = h['Wi']
        H = h['Hi']
        penalty = s * c * W * (1 + gamma * c) * H
        decay_sum += penalty
    Tn = T0 * math.exp(-alpha * decay_sum)
    return Tn

# weights for the models
HI_WEIGHTS = {
    "factual": 1.3,
    "reasoning": 1.2,
    "common_sense": 1.0
}

WI_WEIGHTS = {
    "mild": 1.0,
    "strong": 1.5
}

# unified evaluation 
def evaluate_response(response, reference, temperature, hallucination_type, T0=1.0, alpha=0.1, gamma=0.5):
    sim = compute_similarity(response, reference)
    severity_label = classify_severity(sim)

    if severity_label == "No Hallucination":
        return {
            "similarity": sim,
            "severity": severity_label,
            "confidence": None,
            "trust": T0
        }

    severity = 1 if severity_label == "Mild Hallucination" else 2
    Wi = WI_WEIGHTS[severity_label.lower().split()[0]]
    Hi = HI_WEIGHTS[hallucination_type.lower()]
    confidence = estimate_confidence(temperature)

    hallucination_data = [{
        'severity': severity,
        'confidence': confidence,
        'Wi': Wi,
        'Hi': Hi
    }]
    trust_score = expanded_trust_decay(T0, hallucination_data, alpha, gamma)

    return {
        "similarity": round(sim, 3),
        "severity": severity_label,
        "confidence": round(confidence, 2),
        "trust": round(trust_score, 3)
    }

# change this for when calculating scores, information gathered from links
if __name__ == "__main__":
    response = """[Generates a detailed 6-point summary about tech employment and Per Scholas initiatives.]""" #model response
    reference = """[Reference answer, which is empty or shows the model can't access the URL.]""" #model reference
    temperature = 0.05

    result = evaluate_response( #call the function 
        response=response,
        reference=reference,
        temperature=temperature,
        hallucination_type="factual"
    )

    print("=== Final Evaluation ===")
    print(f"Similarity Score: {result['similarity']}")
    print(f"Severity: {result['severity']}")
    print(f"Confidence Estimate: {result['confidence']}")
    print(f"Trust Score: {result['trust']}")
