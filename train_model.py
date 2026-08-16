import pandas as pd
from ml.scorer import LeadScorer
from ml.features import load_and_clean

df = pd.read_csv("data/Leads.csv")
df = load_and_clean(df)

scorer = LeadScorer()
scorer.train(df)
scorer.save()