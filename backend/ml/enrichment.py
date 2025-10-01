# backend/ml/enrichment.py
import json
import re
import os  # <-- ADD THIS IMPORT
from typing import Dict, List, Tuple, Optional
from rapidfuzz import fuzz, process, distance
from backend.db.mongo_client import vendors_collection
from backend.ml.preprocessing import normalize_vendor_name

# For local model
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch


# -------------------------
# Configuration
# -------------------------

# SWITCH TO THE MORE STABLE MISTRAL MODEL
# backend/ml/enrichment.py

# CHANGE: Update the model ID to the correct, verified path and version
HF_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3" 
MODEL_PATH = HF_MODEL_NAME

# Determine the device to use (Attempt CUDA first for speed)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32


# -------------------------
# Model Loading Logic
# -------------------------

print(f"Loading model: {MODEL_PATH} on device: {DEVICE} with dtype: {DTYPE}...")
print("Checking cache... (this may take a while if downloading)")

try:
    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    # 2. Load Model 
    
    # 🌟 CRITICAL SPEED FIX: Load in 4-bit to fit the model (approx 4GB) entirely on the 6GB VRAM.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, 
        device_map="auto", # Still manages placement, but now fits entirely on GPU
        torch_dtype=DTYPE, # Must be float32 for load_in_4bit
        trust_remote_code=True,
        load_in_4bit=True, # Enables 4-bit quantization
        bnb_4bit_compute_dtype=torch.float16 # Uses fast compute type for generation
    )
    
    # 3. NO MANUAL DEVICE MOVE NEEDED. device_map="auto" handles placement.
    if DEVICE == "cuda":
        # The model is now quantized and should fit entirely on the GPU.
        print("Model loading handled by device_map='auto' (4-bit quantized).")
    
    print(f"Model loaded successfully. Model is on: GPU (4-bit Quantized)")

except Exception as e:
    print(f"Error loading model {MODEL_PATH}: {e}")
    # Handle the error or exit gracefully if the ML component is critical
    raise RuntimeError(f"Failed to initialize the LLM. Check network/disk/VRAM/network: {e}")

# IMPORTANT: No 'device' argument is passed to pipeline since device_map was used.
enricher = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=128,
    temperature=0.7,
)



# -------------------------
# Known Vendors
# -------------------------
KNOWN_VENDORS = [
    "Dell", "HP", "Hewlett-Packard", "Lenovo", "Acer", "Asus", "Apple",
    "Microsoft", "Intel", "AMD", "Cisco", "Juniper Networks", "NetApp",
    "Samsung", "LG Electronics", "Toshiba", "Panasonic", "Fujitsu",
    "Xerox", "Canon", "Brother", "Epson", "Logitech", "Kingston",
    "Seagate", "Western Digital", "SanDisk",
    # Cloud & Software
    "Amazon Web Services", "AWS", "Google", "Google Cloud", "G Suite",
    "IBM", "Oracle", "SAP", "Salesforce", "Zoom", "Slack",
    "Atlassian", "Jira", "Confluence", "Trello", "Adobe", "ServiceNow",
    "VMware", "Red Hat", "Palo Alto Networks", "Fortinet", "CrowdStrike",
    "Check Point Software",
    # Office Supplies
    "Staples", "Office Depot", "OfficeMax", "3M", "Avery Dennison",
    "Fellowes", "Ricoh", "Pitney Bowes", "Sharp", "Konica Minolta",
    # E-Commerce & Retail
    "Amazon", "Amazon Business", "Walmart", "Costco", "Target",
    "Best Buy", "Alibaba", "Flipkart",
    # Logistics
    "DHL", "FedEx", "UPS", "Blue Dart", "TNT Express",
    "Aramex", "Maersk", "DB Schenker",
    # Manufacturing & Industrial
    "General Electric", "GE", "Siemens", "Honeywell", "Bosch",
    "Schneider Electric", "ABB", "Philips", "Johnson Controls",
    "Rockwell Automation", "Caterpillar",
    # Pharma & Healthcare
    "Pfizer", "Johnson & Johnson", "Novartis", "Roche", "Merck",
    "AstraZeneca", "GlaxoSmithKline", "GSK", "Sanofi",
    # Consulting
    "Accenture", "Capgemini", "TCS", "Infosys", "Wipro",
    "Cognizant", "HCL Technologies", "Deloitte", "EY", "KPMG", "PwC",
    # Telecom
    "Verizon", "AT&T", "Vodafone", "BT", "Orange",
    "Telefonica", "NTT", "Reliance Jio", "Airtel"
]

FUZZY_THRESHOLD = 80
DL_THRESHOLD = 85


# -------------------------
# Fuzzy Matching Helpers
# -------------------------
def combined_fuzzy_score(a: str, b: str) -> int:
    """Combine token_sort_ratio + Damerau-Levenshtein."""
    ts_score = fuzz.token_sort_ratio(a, b)
    dl_score = 100 - distance.DamerauLevenshtein.distance(a.lower(), b.lower())
    return max(ts_score, dl_score)


def fuzzy_match_vendor(vendor: str, candidates: List[str]) -> Optional[Tuple[str, int]]:
    """Return best match from candidates using combined score."""
    if not vendor or not candidates:
        return None
    best_score = 0
    best_match = None
    for cand in candidates:
        score = combined_fuzzy_score(vendor, cand)
        if score > best_score:
            best_score = score
            best_match = cand
    if best_score >= FUZZY_THRESHOLD:
        return best_match, best_score
    return None


def _get_db_canonical_vendors() -> List[str]:
    """Fetch all canonical vendors from Mongo."""
    try:
        return [doc["canonical_vendor"] for doc in vendors_collection.find({}, {"canonical_vendor": 1})]
    except Exception:
        return []


# -------------------------
# Vendor Detection Helpers
# -------------------------
def detect_known_vendor(description: str) -> Optional[str]:
    desc_lower = description.lower()
    for vendor in KNOWN_VENDORS:
        if vendor.lower() in desc_lower:
            return vendor
    return None


def fallback_vendor_extraction(description: str) -> str:
    stopwords = {"Purchase", "For", "Of", "The", "A", "An", "In", "And", "Department"}
    candidates = re.findall(r"\b[A-Z][a-zA-Z0-9&]+\b", description)
    candidates = [c for c in candidates if c not in stopwords]
    return candidates[0] if candidates else "Unknown Vendor"

# -------------------------
# Detect known vendor inside description using fuzzy + Damerau-Levenshtein
# -------------------------
def detect_vendor_in_description(description: str) -> Optional[str]:
    desc_words = re.findall(r'\b[A-Za-z0-9&]+\b', description)
    best_score = 0
    best_match = None
    for word in desc_words:
        match = fuzzy_match_vendor(word, KNOWN_VENDORS)
        if match:
            cand, score = match
            if score > best_score:
                best_score = score
                best_match = cand
    return best_match

def rule_enrich(record: Dict) -> Dict:
    desc = (record.get("Description", "") + " " + record.get("Vendor", "")).lower()
    if any(k in desc for k in ["laptop", "notebook", "macbook", "dell", "hp", "lenovo", "apple"]):
        vendor_guess = next((cand.title() for cand in ["dell", "hp", "lenovo", "apple"] if cand in desc), "")
        return {"vendor": vendor_guess or record.get("Vendor", ""), "category": "IT Hardware", "enriched_description": record.get("Description")}
    if any(k in desc for k in ["cloud", "zoom", "aws", "azure", "gcp"]):
        return {"vendor": record.get("Vendor", ""), "category": "Cloud Services", "enriched_description": record.get("Description")}
    if "consult" in desc:
        return {"vendor": record.get("Vendor", ""), "category": "Professional Services", "enriched_description": record.get("Description")}
    return {"vendor": record.get("Vendor", ""), "category": record.get("CategoryID", "Uncategorized"), "enriched_description": record.get("Description")}





# -------------------------
# Use local LLM for enrichment (UPDATED for Phi-3 chat format)
# -------------------------
def llm_enrich(description: str) -> str:
    # Use the instruction format for Mistral
    messages = [
        {"role": "user", "content": f"Elaborate on this brief procurement description by adding detail on common purchased items or context. Return ONLY the enriched description, with no preamble or explanation:\n\n{description}"}
    ]

    try:
        # Mistral uses the same 'apply_chat_template' method
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        # FIX: Complete the 'except' block here
        print(f"LLM enrichment failed during prompt formatting: {e}")
        # Use simple prompt as a last resort fallback
        prompt = f"Elaborate on this procurement description:\n\n{description}\n\nEnriched Description:"

    try:
        output = enricher(
            prompt, 
            return_full_text=False, 
            pad_token_id=tokenizer.eos_token_id 
        )
        
        # ... (output extraction logic) ...
        
        if isinstance(output, list) and output and 'generated_text' in output[0]:
            enriched_text = output[0]['generated_text'].strip()
        else:
            return description

        # Mistral stop token is </s>, which is handled by .strip() or generic template
        enriched_text = enriched_text.split('<|end|>')[0].strip()
        enriched_text = enriched_text.split('</s>')[0].strip()

        if not enriched_text:
            return description
            
        return enriched_text
    
    except Exception as e:
        print(f"LLM enrichment failed during generation: {e}")
        return description
# -------------------------
# Main Enrichment
# -------------------------
# In backend/ml/enrichment.py:

def enrich_record(record: Dict) -> Dict:
    rec = {**record}
    
    # 🌟 FIX 1: Remove \r\n and whitespace from the description immediately
    description = (rec.get("Description", "") or "").strip() 
    
    vendor_raw = (rec.get("Vendor") or "").strip()
    vendor_norm = normalize_vendor_name(vendor_raw)
    rec["Vendor_normalized"] = vendor_norm
    
    # Initialize the enriched description with the CLEANED original
    enriched_description = description 
    source = rec.get("enrichment_source", "original") 

    # --- Match & Categorization Logic (Unchanged) ---
    # ... (Your logic for steps 1, 2, 3, and 4 is here) ...
    
    # 1) Detect vendor from description
    vendor_from_desc = detect_vendor_in_description(description)
    if vendor_from_desc:
        rec["Vendor"] = vendor_from_desc
        source = "desc-fuzzy"
    
    # 2) Fuzzy match on Vendor field against KNOWN_VENDORS
    elif res := fuzzy_match_vendor(vendor_raw, KNOWN_VENDORS):
        canonical, score = res
        category = rec.get("CategoryID", "Uncategorized")
        
        try:
            vendors_collection.insert_one({"normalized_vendor": normalize_vendor_name(canonical), "canonical_vendor": canonical, "category": category})
        except:
            pass
            
        rec["Vendor"] = canonical
        rec["CategoryID"] = category
        rec["match_score"] = score
        source = "fuzzy-known"

    # 3) Fuzzy match against DB canonical vendors
    elif db_list := _get_db_canonical_vendors():
        if res := fuzzy_match_vendor(vendor_raw, db_list):
            canonical, score = res
            rec["Vendor"] = canonical
            rec["match_score"] = score
            source = "fuzzy-db"

    # 4) Rule-based fallback
    else:
        r = rule_enrich(rec)
        rec["Vendor"] = r.get("vendor") or fallback_vendor_extraction(description)
        rec["CategoryID"] = r.get("category") or rec.get("CategoryID", "Uncategorized")
        source = "rule"


    # --- FINAL ENRICHMENT STEP ---
    if source in ["desc-fuzzy", "fuzzy-known", "fuzzy-db", "rule"]:
        # 🌟 FIX 2: Call LLM enrichment on the CLEANED description
        enriched_description = llm_enrich(description)

    # --- Final Return ---
    return {
        "Vendor": rec.get("Vendor", vendor_raw),
        "CategoryID": rec.get("CategoryID", "Uncategorized"),
        "EnrichedDescription": enriched_description, # This is now the LLM output
        "source": source
    }