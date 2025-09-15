import json
from backend.db.mongo_client import vendors_collection
from backend.ml.preprocessing import normalize_vendor_name

# ---- STEP 1: LLaMA fallback (use HuggingFace lightweight model) ----
from transformers import pipeline

# Small LLaMA-like model (fast for enrichment)
enrichment_model = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    device_map="auto"
)

def enrich_with_llama(vendor_name: str, description: str = "") -> dict:
    """
    Use LLaMA model to guess missing category if vendor not in DB.
    Returns dict with vendor_name + predicted category.
    """
    prompt = f"""
    You are an enrichment assistant for procurement data.
    Vendor: {vendor_name}
    Description: {description}

    Predict the most likely procurement category in ONE word or short phrase.
    Example: "Software", "IT Services", "Manufacturing", "Consulting".
    """
    response = enrichment_model(prompt, max_new_tokens=50, temperature=0.2)
    category_guess = response[0]["generated_text"].split("\n")[0].strip()

    return {
        "vendor_name": vendor_name,
        "category": category_guess
    }

# ---- STEP 2: Main Enrichment Pipeline ----
def enrich_records(json_data: str) -> str:
    """
    Takes a JSON string of records, enriches vendor info,
    and returns enriched JSON string.
    """
    try:
        records = json.loads(json_data)
    except Exception as e:
        raise ValueError(f"Invalid JSON input: {e}")

    enriched_records = []

    for record in records:
        vendor_raw = record.get("Vendor", "")
        description = record.get("Description", "")
        category = record.get("CategoryID", "")

        # Normalize vendor
        vendor_clean = normalize_vendor_name(vendor_raw)

        # 1. Check MongoDB first
        existing = vendors_collection.find_one({"vendor_name": vendor_clean})
        if existing:
            record["Vendor"] = vendor_clean
            record["CategoryID"] = existing["category"]
            print(f"✅ Found in DB: {vendor_clean} -> {existing['category']}")
        else:
            # 2. If not found → use LLaMA fallback
            llama_enriched = enrich_with_llama(vendor_clean, description)
            record["Vendor"] = vendor_clean
            record["CategoryID"] = llama_enriched["category"]

            # Insert new vendor into MongoDB
            vendors_collection.insert_one({
                "vendor_name": vendor_clean,
                "category": llama_enriched["category"]
            })
            print(f"🆕 Added to DB: {vendor_clean} -> {llama_enriched['category']}")

        enriched_records.append(record)

    # Return final enriched JSON string
    return json.dumps(enriched_records, indent=2)
