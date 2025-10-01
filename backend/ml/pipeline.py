# backend/ml/pipeline.py
import json
from backend.ml.preprocessing import SpendPreprocessor
from backend.ml.classifier import TextClassifier
from backend.ml.enrichment import enrich_record
from backend.db.mongo_client import procurements_collection

class SpendPipeline:
    def __init__(self, classifier: TextClassifier = None):
        self.pre = SpendPreprocessor()
        self.classifier = classifier or TextClassifier()

    def process_record(self, record: dict) -> dict:
        """
        1) Preprocess record
        2) Classify (if CategoryID missing)
        3) Enrich (vendor + category) using hybrid: MongoDB + HF/LLaMA + rule/keyword fallback
        4) Persist enriched record into procurements collection
        5) Return enriched record with standardized keys
        """
        # ---- Step 1: Preprocess ----
        rec = self.pre.preprocess_record(record)

        # ---- Step 2: Classification if CategoryID missing ----
        if not rec.get("CategoryID"):
            pred = self.classifier.predict(
                rec.get("Description", ""),
                rec.get("Vendor", "")
            )
            rec["CategoryID"] = pred.get("label", "")
            rec["category_confidence"] = pred.get("confidence", 0.0)

        # ---- Step 3: Enrichment (hybrid) ----
        enr = enrich_record(rec)

        # ---- Step 4: Merge enrichment results ----
        rec["Vendor"] = enr.get("Vendor", rec.get("Vendor"))
        rec["CategoryID"] = enr.get("CategoryID", rec.get("CategoryID"))
        rec["EnrichedDescription"] = enr.get("EnrichedDescription", rec.get("Description"))
        rec["enrichment_source"] = enr.get("source", "unknown")

        # ---- Step 5: Persist to procurements collection ----
        try:
            procurements_collection.insert_one(rec)
        except Exception as e:
            print("Failed to insert procurement record:", e)

        return rec

    def process_file(self, input_json_path: str, output_json_path: str = None):
        """
        Process a JSON file containing an array of procurement records.
        Returns a list of enriched records.
        Optionally writes to output JSON file.
        """
        with open(input_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        out = [self.process_record(rec) for rec in data]

        if output_json_path:
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)

        return out
