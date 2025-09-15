from bson import ObjectId

def serialize_doc(doc: dict) -> dict:
    """Convert MongoDB document to JSON serializable dict."""
    if not doc:
        return doc
    serialized = {}
    for key, value in doc.items():
        if isinstance(value, ObjectId):
            serialized[key] = str(value)
        else:
            serialized[key] = value
    return serialized

def serialize_docs(docs: list) -> list:
    """Serialize a list of MongoDB documents."""
    return [serialize_doc(doc) for doc in docs]
