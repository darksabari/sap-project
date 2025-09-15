from backend.ml.enrich_pipeline import enrich_records

sample_json = """
[
  {"Vendor": "Microsoft Inc.", "Description": "Office 365 subscription", "CategoryID": ""},
  {"Vendor": "Amazon Web Services", "Description": "Cloud infrastructure", "CategoryID": ""},
  {"Vendor": "Tata Steel Ltd", "Description": "Raw materials for manufacturing", "CategoryID": ""}
]
"""

enriched = enrich_records(sample_json)
print("Final Enriched JSON:\n", enriched)
