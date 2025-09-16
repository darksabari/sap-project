# backend/ml/enrichment.py
import os
import json
import requests
from typing import Dict
from backend.db.mongo_client import vendors_collection
from backend.ml.preprocessing import normalize_vendor_name
from rapidfuzz import fuzz, process  # fuzzy matching

# HuggingFace inference settings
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
        # HF often returns [{"generated_text":"..."}]
        if isinstance(data, list) and "generated_text" in data[0]:
            return data[0]["generated_text"]
        if isinstance(data, dict) and "generated_text" in data:
            return data["generated_text"]
        if isinstance(data, str):
            return data
        return None
    except Exception as e:
        print("HF inference error:", e)
        return None


def rule_enrich(record: Dict) -> Dict:
    """Heuristic rules for enrichment when DB and LLM fail."""
    desc = (record.get("Description", "") + " " + record.get("Vendor", "")).lower()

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
      2. check MongoDB (exact match)
      3. if not found → fuzzy match against Mongo vendors
      4. if not found → try HF inference (if HF_API_KEY provided)
      5. else → rule_enrich fallback
      6. store new vendor into Mongo for future predictability
    """
    rec = {**record}  # shallow copy
    vendor_norm = normalize_vendor_name(rec.get("Vendor", ""))
    rec["Vendor_normalized"] = vendor_norm

    # ---- Step 1: Exact match in Mongo ----
    found = vendors_collection.find_one({"normalized_vendor": vendor_norm})
    if found:
        return {
            "Vendor": found.get("canonical_vendor", vendor_norm),
            "CategoryID": found.get("category", rec.get("CategoryID")),
            "EnrichedDescription": rec.get("Description"),
            "source": "mongo-exact"
        }

    # ---- Step 2: Fuzzy match in Mongo ----
    all_vendors = list(vendors_collection.find({}, {"normalized_vendor": 1, "canonical_vendor": 1, "category": 1}))
    choices = {v["normalized_vendor"]: v for v in all_vendors if "normalized_vendor" in v}
    if choices:
        best_match = process.extractOne(vendor_norm, choices.keys(), scorer=fuzz.ratio)
        if best_match:
            match_name, score, _ = best_match
            if score >= 85:  # threshold
                match = choices[match_name]
                return {
                    "Vendor": match.get("canonical_vendor", match_name),
                    "CategoryID": match.get("category", rec.get("CategoryID")),
                    "EnrichedDescription": rec.get("Description"),
                    "source": f"mongo-fuzzy-{score}"
                }

    # ---- Step 3: HuggingFace inference ----
    if HF_API_KEY:
        prompt = (
            "You are a procurement data assistant. "
            "Given the following record, return ONLY a JSON object with keys: "
            "'vendor' (canonical vendor name), 'category' (human readable category), 'description' (enriched description). "
            f"Record: {json.dumps({'vendor': rec.get('Vendor'), 'description': rec.get('Description')})}"
        )
        resp_text = call_hf_inference(prompt)
        if resp_text:
            start = resp_text.find("{")
            end = resp_text.rfind("}") + 1
            if start != -1 and end != -1:
                try:
                    parsed = json.loads(resp_text[start:end])
                    vendor_canonical = parsed.get("vendor") or rec.get("Vendor") or vendor_norm
                    category_guess = parsed.get("category") or rec.get("CategoryID") or "Uncategorized"
                    enriched_desc = parsed.get("description") or rec.get("Description")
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
                    pass  # fall through to rules

    # ---- Step 4: Rule-based enrichment ----
    r = rule_enrich(rec)
    vendor_canonical = r.get("vendor") or vendor_norm or rec.get("Vendor")
    category_guess = r.get("category") or rec.get("CategoryID") or "Uncategorized"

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
