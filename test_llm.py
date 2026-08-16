from ml.features import load_and_clean
from llm.insights import InsightGenerator

df = load_and_clean("data/Leads.csv")
gen = InsightGenerator()

for i in range(3):
    lead = df.iloc[i]
    fake_score = [85, 55, 25][i]
    result = gen.generate(lead, fake_score)
    print(f"\n--- Lead {i+1} ---")
    print("Score:", result["score"], "| Priority:", result["priority"])
    print("Recommendation:", result["recommendation"])