#!/usr/bin/env python3
import os
import pandas as pd
import random
from faker import Faker
import numpy as np
import textwrap

# ---------- CONFIG ----------
DEFAULT_N = 10000   # change this to 10000 if you want more rows
RANDOM_STATE = 42
OUT_MASTER = "data/processed/master_clean.csv"
OUT_TRAIN_CLEAN = "data/processed/train_clean.csv"
OUT_VAL_CLEAN = "data/processed/val_clean.csv"
OUT_TEST_CLEAN = "data/processed/test_clean.csv"
OUT_TRAIN_NOISY = "data/processed/train_noisy.csv"
OUT_VAL_NOISY = "data/processed/val_noisy.csv"
OUT_TEST_NOISY = "data/processed/test_noisy.csv"
OUT_INFERENCE = "data/raw/inference_only.csv"
# ----------------------------

fake = Faker()
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# categories & vendors (kept compact here; reuse your extended lists if needed)
CATEGORIES = [
    "IT Hardware", "IT Software", "Cloud Services", "Networking Equipment",
    "Office Supplies", "Stationery", "Furniture", "Printing Services",
    "Professional Services", "Consulting", "Legal Services", "Audit & Tax",
    "Travel & Accommodation", "Flights", "Hotels", "Car Rentals",
    "Marketing Services", "Advertising", "Events", "Promotional Items",
    "Logistics", "Courier Services", "Warehousing", "Freight Forwarding",
    "Utilities", "Electricity", "Water Supply", "Internet Services",
    "Healthcare Services", "Medical Supplies", "Pharmaceuticals", "Insurance",
    "Construction Services", "Civil Works", "Interior Design", "Facility Management",
]

VENDORS = {
    "IT Hardware": ["Apple Inc.", "Dell Technologies", "HP", "Lenovo", "Asus", "Acer", "Cisco"],
    "IT Software": ["Microsoft", "Adobe", "SAP", "Oracle", "Autodesk", "Salesforce", "Atlassian"],
    "Cloud Services": ["AWS", "Google Cloud", "Microsoft Azure", "IBM Cloud", "DigitalOcean"],
    "Networking Equipment": ["Cisco", "Juniper Networks", "Arista", "Netgear", "TP-Link"],
    "Office Supplies": ["Staples", "Office Depot", "3M", "Canon", "Brother", "Bic"],
    "Stationery": ["Pilot", "Faber-Castell", "Staedtler", "Parker", "PaperMate"],
    "Furniture": ["IKEA", "Steelcase", "Herman Miller", "Godrej", "HNI Corp"],
    "Printing Services": ["FedEx Office", "Vistaprint", "RR Donnelley", "Canon Printing"],
    "Professional Services": ["Accenture", "Capgemini", "Infosys", "TCS", "Wipro"],
    "Consulting": ["Deloitte", "PwC", "EY", "KPMG", "McKinsey", "BCG", "Bain"],
    "Legal Services": ["Baker McKenzie", "Clifford Chance", "DLA Piper", "Linklaters"],
    "Audit & Tax": ["EY", "PwC", "KPMG", "Deloitte", "Grant Thornton"],
    "Travel & Accommodation": ["Airbnb", "Uber", "Delta Airlines", "Marriott", "Hilton"],
    "Flights": ["Delta", "United Airlines", "Lufthansa", "Emirates", "Qatar Airways"],
    "Hotels": ["Marriott", "Hilton", "Hyatt", "IHG", "Taj Hotels"],
    "Car Rentals": ["Hertz", "Avis", "Enterprise", "Sixt", "Zoomcar"],
    "Marketing Services": ["WPP", "Publicis", "Omnicom", "Havas", "Dentsu"],
    "Advertising": ["Google Ads", "Meta Ads", "LinkedIn Ads", "Twitter Ads"],
    "Events": ["Eventbrite", "Cvent", "MCH Group", "Informa"],
    "Promotional Items": ["VistaPrint", "Printful", "Custom Ink", "Zazzle"],
    "Logistics": ["DHL", "FedEx", "UPS", "Blue Dart", "XPO Logistics"],
    "Courier Services": ["DHL Express", "FedEx Express", "UPS Ground", "DTDC"],
    "Warehousing": ["Prologis", "DHL Supply Chain", "GLP", "XPO Warehousing"],
    "Freight Forwarding": ["Kuehne + Nagel", "DB Schenker", "Expeditors", "CEVA Logistics"],
    "Utilities": ["ConEdison", "PG&E", "EDF Energy", "Reliance Power"],
    "Electricity": ["National Grid", "Tata Power", "NextEra Energy"],
    "Water Supply": ["Veolia", "Suez", "Thames Water", "American Water"],
    "Internet Services": ["Comcast", "AT&T", "Verizon", "Jio", "Airtel"],
    "Healthcare Services": ["Apollo Hospitals", "Fortis", "UnitedHealth", "CVS Health"],
    "Medical Supplies": ["Medtronic", "Johnson & Johnson", "GE Healthcare", "Philips Healthcare"],
    "Pharmaceuticals": ["Pfizer", "Novartis", "Roche", "Merck", "AstraZeneca"],
    "Insurance": ["AIG", "Allianz", "AXA", "LIC", "Prudential"],
    "Construction Services": ["Bechtel", "L&T", "Skanska", "Fluor"],
    "Civil Works": ["China State Construction", "Turner Construction", "Jacobs"],
    "Interior Design": ["HOK", "Perkins+Will", "Gensler", "HDR"],
    "Facility Management": ["CBRE", "JLL", "Sodexo", "ISS Facility Services"],
}

# Templates per category for realistic procurement-style descriptions
TEMPLATES = {
    "IT Hardware": [
        "{vendor} {item} purchased for {dept} department",
        "Procurement of {vendor} {item} for new hires",
        "{vendor} {item} (unit) - for replacement"
    ],
    "IT Software": [
        "{vendor} software license renewal for {dept}",
        "Subscription to {vendor} cloud application",
        "Annual support contract for {vendor} software"
    ],
    "Cloud Services": [
        "Cloud service subscription with {vendor} for project {project}",
        "{vendor} compute credits for {dept}",
    ],
    "Flights": [
        "Flight booking with {vendor} for business travel",
        "Air ticket purchased from {vendor}"
    ],
    "Hotels": [
        "Hotel accommodation (business) at {vendor}",
        "Conference lodging booked with {vendor}"
    ],
    "Consulting": [
        "Consulting engagement with {vendor} for {project}",
        "{vendor} advisory services for finance transformation"
    ],
    # fallback for categories not explicit above
    "default": [
        "{vendor} supply of {item} for {dept}",
        "Purchase of {item} from {vendor} for {dept}",
        "Services provided by {vendor} for project {project}"
    ],
}

ITEMS = [
    "laptop", "docking station", "monitor", "keyboard", "mouse", "printer",
    "ink cartridge", "office chair", "desk", "server", "router", "switch",
    "antivirus license", "backup service", "consulting day", "training seat",
    "hotel night", "air ticket"
]

PROJECTS = [
    "ERP rollout", "Digital strategy", "Data platform", "Website revamp",
    "Migration project", "Security audit", "Cloud migration"
]

DEPARTMENTS = ["IT", "Finance", "HR", "Marketing", "Operations", "Legal", "Admin"]

# ensure directories exist relative to repo root (so run from anywhere)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

def generate_description(category, vendor, dept):
    templates = TEMPLATES.get(category, TEMPLATES["default"])
    template = random.choice(templates)
    item = random.choice(ITEMS)
    project = random.choice(PROJECTS)
    return template.format(vendor=vendor, item=item, dept=dept, project=project)

def generate_record():
    category = random.choice(CATEGORIES)
    vendor = random.choice(VENDORS.get(category, ["Generic Vendor Inc."]))
    dept = random.choice(DEPARTMENTS)
    return {
        "TransactionID": fake.uuid4(),
        "Description": generate_description(category, vendor, dept),
        "Vendor": vendor,
        "Amount": round(random.uniform(50, 15000), 2),
        "Department": dept,
        "Date": str(fake.date_this_decade()),
        "CategoryID": category,
    }

def split_and_save(df, prefix_clean=True):
    n = len(df)
    train_end = int(0.7 * n)
    val_end = train_end + int(0.15 * n)

    shuffled = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    train = shuffled.iloc[:train_end].reset_index(drop=True)
    val = shuffled.iloc[train_end:val_end].reset_index(drop=True)
    test = shuffled.iloc[val_end:].reset_index(drop=True)
    return train, val, test

def add_noise(df):
    noisy = df.copy()
    for idx in noisy.index:
        # 20%: mangle vendor (abbrev/truncate)
        if random.random() < 0.20 and noisy.at[idx, "Vendor"]:
            v = noisy.at[idx, "Vendor"]
            # simple abbreviation or small typo
            if len(v) > 6 and random.random() < 0.6:
                noisy.at[idx, "Vendor"] = v[:3] + " " + v.split()[0]
            else:
                noisy.at[idx, "Vendor"] = v.replace(" ", "")[:6]
        # 10%: drop category label
        if random.random() < 0.10:
            noisy.at[idx, "CategoryID"] = ""
        # 5%: blank vendor
        if random.random() < 0.05:
            noisy.at[idx, "Vendor"] = ""
        # 10%: inject a small typo into description
        if random.random() < 0.10 and noisy.at[idx, "Description"]:
            s = noisy.at[idx, "Description"]
            i = random.randint(0, max(0, len(s)-1))
            noisy.at[idx, "Description"] = s[:i] + random.choice("abcdefghijklmnopqrstuvwxyz") + s[i+1:]
    return noisy

def main(n=DEFAULT_N):
    print(f"Generating synthetic procurement-style data with N={n} rows ...")
    df = pd.DataFrame([generate_record() for _ in range(n)])

    # Save master
    master_path = os.path.join(PROCESSED_DIR, "master_clean.csv")
    df.to_csv(master_path, index=False)

    # split clean
    train, val, test = split_and_save(df)
    train.to_csv(os.path.join(PROCESSED_DIR, "train_clean.csv"), index=False)
    val.to_csv(os.path.join(PROCESSED_DIR, "val_clean.csv"), index=False)
    test.to_csv(os.path.join(PROCESSED_DIR, "test_clean.csv"), index=False)

    # noisy copy and split
    noisy_df = add_noise(df)
    train_n, val_n, test_n = split_and_save(noisy_df)
    train_n.to_csv(os.path.join(PROCESSED_DIR, "train_noisy.csv"), index=False)
    val_n.to_csv(os.path.join(PROCESSED_DIR, "val_noisy.csv"), index=False)
    test_n.to_csv(os.path.join(PROCESSED_DIR, "test_noisy.csv"), index=False)

    # inference-only sample (unlabeled)
    inference_sample = df.sample(n=min(50, max(1, int(0.01 * n))), random_state=RANDOM_STATE).drop(columns=["CategoryID"])
    inference_path = os.path.join(RAW_DIR, "inference_only.csv")
    inference_sample.to_csv(inference_path, index=False)

    # Print summary & small preview
    def print_info(path, name):
        try:
            d = pd.read_csv(path)
            print(f"  - {name}: {path} (rows={len(d)})")
            print("    sample:")
            print(textwrap.indent(d.head(2).to_string(index=False), "      "))
        except Exception as e:
            print(f"  - {name}: failed to read {path}: {e}")

    print("\nFiles generated:")
    print_info(master_path, "master_clean")
    print_info(os.path.join(PROCESSED_DIR, "train_clean.csv"), "train_clean")
    print_info(os.path.join(PROCESSED_DIR, "val_clean.csv"), "val_clean")
    print_info(os.path.join(PROCESSED_DIR, "test_clean.csv"), "test_clean")
    print_info(os.path.join(PROCESSED_DIR, "train_noisy.csv"), "train_noisy")
    print_info(os.path.join(PROCESSED_DIR, "val_noisy.csv"), "val_noisy")
    print_info(os.path.join(PROCESSED_DIR, "test_noisy.csv"), "test_noisy")
    print_info(inference_path, "inference_only")

    print("\n✅ Done.")

if __name__ == "__main__":
    # run using default or change here:
    main(DEFAULT_N)
