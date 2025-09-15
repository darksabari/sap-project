# backend/api/main.py
import json
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from backend.ml.pipeline import SpendPipeline
from backend.db.mongo_client import procurements_collection

load_dotenv()

app = FastAPI(title="Spend Classification & Enrichment API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change in production
    allow_methods=["*"],
    allow_headers=["*"]
)

pipeline = SpendPipeline()


# --------------------------
# Helper function to serialize MongoDB ObjectId
# --------------------------
from bson import ObjectId

def serialize_doc(doc: dict) -> dict:
    if not doc:
        return doc
    return {k: str(v) if isinstance(v, ObjectId) else v for k, v in doc.items()}

def serialize_docs(docs: list) -> list:
    return [serialize_doc(d) for d in docs]


# --------------------------
# POST /process
# --------------------------
@app.post("/process")
async def process_file(file: UploadFile = File(...)):
    if file.content_type != "application/json":
        raise HTTPException(status_code=400, detail="Only application/json file supported")

    content = await file.read()
    try:
        records = json.loads(content)
        if not isinstance(records, list):
            raise ValueError("Input JSON must be a list of records")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    processed_records = [pipeline.process_record(r) for r in records]

    # Remove any existing _id to avoid duplicate key errors
    for r in processed_records:
        r.pop("_id", None)

    if processed_records:
        insert_result = procurements_collection.insert_many(processed_records)
        inserted_docs = list(procurements_collection.find({"_id": {"$in": insert_result.inserted_ids}}))
        serialized_docs = serialize_docs(inserted_docs)
    else:
        serialized_docs = []

    return {
        "inserted_count": len(serialized_docs),
        "data": serialized_docs
    }


# --------------------------
# GET /records
# --------------------------
@app.get("/records")
def get_recent_records(limit: int = 50):
    docs = list(procurements_collection.find().sort("_id", -1).limit(limit))
    serialized_docs = serialize_docs(docs)
    return {"count": len(serialized_docs), "results": serialized_docs}
