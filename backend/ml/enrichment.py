# backend/ml/enrichment.py
import os
import json
import requests
from typing import Dict
from backend.db.mongo_client import vendors_collection
from backend.ml.preprocessing import normalize_vendor_name

HF_API_KEY = os.getenv("HF_API_KEY")  # optional
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "meta-llama/Llama-2-7b-chat-hf")  # optional hosted model

def call_hf_inference(prompt: str, max_tokens: int = 150):
    """Call HuggingFace Inference API (requires HF_API_KEY). Returns raw text or None."""
    if not HF_API_KEY:
        return None
    url = f"https://api-inference.huggingface.co/models/{HF_MODEL_ID}"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "temperature": 0.2}}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # HF often returns [{"generated_text":"..."}] for text generation models
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        # sometimes returns {"error":...} or string
        if isinstance(data, dict) and "generated_text" in data:
            return data["generated_text"]
        # sometimes it's directly a string
        if isinstance(data, str):
            return data
        return None
    except Exception as e:
        print("HF inference error:", e)
        return None

def rule_enrich(record: Dict) -> Dict:
    desc = (record.get("Description", "") + " " + record.get("Vendor", "")).lower()
    # heuristics
    if any(k in desc for k in ["laptop", "notebook", "macbook", "dell", "hp", "lenovo"]):
        vendor_guess = ""
        for cand in ["dell", "hp", "lenovo", "apple"]:
            if cand in desc:
                vendor_guess = cand.title()
                break
        return {
            "vendor": vendor_guess or (record.get("Vendor") or ""),
            "category": "IT Hardware",
            "enriched_description": record.get("Description")
        }
    if "cloud" in desc or "aws" in desc or "azure" in desc or "gcp" in desc:
        return {
            "vendor": record.get("Vendor") or "",
            "category": "Cloud Services",
            "enriched_description": record.get("Description")
        }
    if "consult" in desc:
        return {
            "vendor": record.get("Vendor") or "",
            "category": "Professional Services",
            "enriched_description": record.get("Description")
        }
    # default fallback
    return {
        "vendor": record.get("Vendor") or "",
        "category": record.get("CategoryID") or "Uncategorized",
        "enriched_description": record.get("Description")
    }

def enrich_record(record: Dict) -> Dict:
    """
    Steps:
      1. normalize vendor
      2. check vendors_collection (Mongo)
      3. if found -> return canonical vendor + category
      4. else -> try HF inference (if HF_API_KEY provided)
      5. else -> rule_enrich fallback
      6. store new vendor into Mongo for future predictability
    """
    rec = {**record}  # shallow copy
    vendor_norm = normalize_vendor_name(rec.get("Vendor", ""))
    rec["Vendor_normalized"] = vendor_norm

    # 1. Check MongoDB known vendors
    found = vendors_collection.find_one({"normalized_vendor": vendor_norm})
    if found:
        return {
            "Vendor": found.get("canonical_vendor", vendor_norm),
            "CategoryID": found.get("category", rec.get("CategoryID")),
            "EnrichedDescription": rec.get("Description"),
            "source": "mongo"
        }

    # 2. Try HF LLM if available
    if HF_API_KEY:
        prompt = (
            "You are a procurement data assistant. "
            "Given the following record, return ONLY a JSON object with keys: "
            "'vendor' (a canonical vendor name), 'category' (human readable category), 'description' (enriched description). "
            f"Record: {json.dumps({'vendor': rec.get('Vendor'), 'description': rec.get('Description')})}"
        )
        resp_text = call_hf_inference(prompt)
        if resp_text:
            # Extract JSON from LLM output
            start = resp_text.find("{")
            end = resp_text.rfind("}") + 1
            if start != -1 and end != -1:
                try:
                    parsed = json.loads(resp_text[start:end])
                    vendor_canonical = parsed.get("vendor") or rec.get("Vendor") or vendor_norm
                    category_guess = parsed.get("category") or rec.get("CategoryID") or "Uncategorized"
                    enriched_desc = parsed.get("description") or rec.get("Description")
                    # store into MongoDB for future
                    vendors_collection.insert_one({
                        "normalized_vendor": vendor_norm,
                        "canonical_vendor": vendor_canonical,
                        "category": category_guess
                    })
                    return {
                        "Vendor": vendor_canonical,
                        "CategoryID": category_guess,
                        "EnrichedDescription": enriched_desc,
                        "source": "hf"
                    }
                except Exception:
                    # fall back to rules if parsing fails
                    pass

    # 3. Rule fallback
    r = rule_enrich(rec)
    vendor_canonical = r.get("vendor") or vendor_norm or rec.get("Vendor")
    category_guess = r.get("category") or rec.get("CategoryID") or "Uncategorized"
    # store into MongoDB so next time it's predictable
    try:
        vendors_collection.insert_one({
            "normalized_vendor": vendor_norm,
            "canonical_vendor": vendor_canonical,
            "category": category_guess
        })
    except Exception as e:
        print("Failed to insert vendor into Mongo:", e)

    return {
        "Vendor": vendor_canonical,
        "CategoryID": category_guess,
        "EnrichedDescription": r.get("enriched_description"),
        "source": "rule"
    }
