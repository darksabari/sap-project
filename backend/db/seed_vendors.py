# backend/db/seed_vendors.py
from pymongo import MongoClient

def seed_vendors():
    client = MongoClient("mongodb://localhost:27017/")
    db = client["spend_db"]
    vendors = db["vendors"]

    # Drop old collection (⚠️ deletes all existing vendor data)
    vendors.drop()

    vendor_data = [
        {"vendor": "Dell", "normalized_name": "dell", "category": "IT Hardware > Laptops/Computers"},
        {"vendor": "HP", "normalized_name": "hp", "category": "IT Hardware > Laptops/Computers"},
        {"vendor": "Apple", "normalized_name": "apple", "category": "IT Hardware > Laptops/Computers"},
        {"vendor": "Lenovo", "normalized_name": "lenovo", "category": "IT Hardware > Laptops/Computers"},
    ]

    vendors.insert_many(vendor_data)
    print("Vendors reseeded with new schema.")

if __name__ == "__main__":
    seed_vendors()
