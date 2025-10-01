import json
import os
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from backend.ml.pipeline import SpendPipeline
from backend.db.mongo_client import procurements_collection
from bson import ObjectId

load_dotenv()

app = FastAPI(title="Spend Classification & Enrichment API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

pipeline = SpendPipeline()

# --------------------------
# Helper functions
# --------------------------
def serialize_doc(doc: dict) -> dict:
    """Convert MongoDB ObjectId to str recursively"""
    if not doc:
        return doc
    new_doc = {}
    for k, v in doc.items():
        if isinstance(v, ObjectId):
            new_doc[k] = str(v)
        elif isinstance(v, list):
            new_doc[k] = [serialize_doc(i) if isinstance(i, dict) else i for i in v]
        elif isinstance(v, dict):
            new_doc[k] = serialize_doc(v)
        else:
            new_doc[k] = v
    return new_doc

def serialize_docs(docs: list) -> list:
    return [serialize_doc(d) for d in docs]

# --------------------------
# POST /process (JSON file upload)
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

    processed_records = []
    for r in records:
        rec = pipeline.process_record(r)
        rec.pop("_id", None)  # ensure new ObjectId
        processed_records.append(rec)

    if processed_records:
        procurements_collection.insert_many(processed_records)

    return {"inserted_count": len(processed_records), "data": serialize_docs(processed_records)}

# --------------------------
# POST /process-text
# --------------------------
@app.post("/process-text")
async def process_text(description: str = Form(...)):
    record = {"Description": description}
    processed_record = pipeline.process_record(record)
    processed_record.pop("_id", None)
    processed_record["Original_Description"] = description

    inserted_id = procurements_collection.insert_one(processed_record).inserted_id
    inserted_doc = procurements_collection.find_one({"_id": inserted_id})
    serialized_doc = serialize_doc(inserted_doc)

    return {"data": serialized_doc}

# --------------------------
# GET /records
# --------------------------
@app.get("/records")
def get_recent_records(limit: int = 50):
    docs = list(procurements_collection.find().sort("_id", -1).limit(limit))
    return {"count": len(docs), "results": serialize_docs(docs)}
