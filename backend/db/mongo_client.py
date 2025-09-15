# backend/db/mongo_client.py
from pymongo import MongoClient
import os
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB", "spend_db")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]

# Collections
vendors_collection = db["vendors"]         # known vendor -> canonical + category
procurements_collection = db["procurements"]  # final enriched records
