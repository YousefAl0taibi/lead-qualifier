from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pandas as pd
import io
import joblib

from ml.features import load_and_clean, build_features, NUMERIC_COLS, CATEGORICAL_COLS
from ml.scorer import LeadScorer
from llm.insights import InsightGenerator

app = FastAPI(
    title="LeadQualifier",
    description="AI-powered lead scoring and qualification for sales teams",
    version="1.0.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000","http://localhost:8000",],      
    allow_methods=["GET","POST",],
    allow_headers=["*"],
)

print("Loading models...")
scorer = LeadScorer()
scorer.load("ml/model.joblib")          
insight_gen = InsightGenerator()       
print("Models ready.")


@app.get("/")
def serve_frontend():
    return FileResponse("frontend/index.html")


@app.post("/score")
async def score_leads(file: UploadFile = File(...), top_n: int = 10):
    
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file")

    content = await file.read()
    df_raw = pd.read_csv(io.BytesIO(content))
    required = NUMERIC_COLS + CATEGORICAL_COLS
    missing = [c for c in required if c not in df_raw.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {missing}. Please match the template format."
        )
    try:
        df = load_and_clean(df_raw)
        scores = scorer.score_leads(df)
        df = df.reset_index(drop=True)
        df["score"] = scores           
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=422, detail=f"Could not process file: {e}")
    df_sorted = df.sort_values("score", ascending=False).reset_index(drop=True)

    results = []
    for i, row in df_sorted.head(top_n).iterrows():
        item = {
            "rank": i + 1,
            "score": int(row["score"]),
            "priority": "High" if row["score"] >= 70 else "Medium" if row["score"] >= 40 else "Low",
        }
        if i < top_n:
            insight = insight_gen.generate(row, row["score"])
            item["recommendation"] = insight["recommendation"]
        results.append(item)

    summary = {
        "total_leads": len(df_sorted),
        "high_priority": int((df_sorted["score"] >= 70).sum()),
        "medium_priority": int(((df_sorted["score"] >= 40) & (df_sorted["score"] < 70)).sum()),
        "low_priority": int((df_sorted["score"] < 40).sum()),
    }

    return JSONResponse({"summary": summary, "leads": results})