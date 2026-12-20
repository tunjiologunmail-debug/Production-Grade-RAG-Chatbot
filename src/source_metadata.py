from pathlib import Path


SOURCE_DESCRIPTIONS = {
    "about-us.md": (
        "Company background for Pat Electronics, a fictional UK electronics and "
        "appliance retailer: history since 1998, leadership, 64 store locations, "
        "own-label brands, PatCare services, Pat Rewards, Price Promise, "
        "sustainability, and customer service contacts."
    ),
    "product.md": (
        "Pat Electronics product catalogue as of December 2026, with SKUs, "
        "specifications, and VAT-inclusive prices for TVs, computing, phones, "
        "audio, gaming, smart home, large and small appliances, refurbished items, "
        "delivery, installation, and PatCare Protection plan prices."
    ),
    "return-policy.md": (
        "Pat Electronics returns policy, updated 1 October 2026: change-of-mind "
        "windows (30 days, 45 for Pat Rewards), category exceptions, faulty goods "
        "rights, damaged deliveries, how to return, refund timings, exchanges, "
        "and PatCare plan cancellations."
    ),
    "stakeholder-report.pdf": (
        "Pat Electronics investor and stakeholder report for FY2025/26: financial "
        "results, shareholder breakdown, board of directors, Employee Ownership "
        "Trust, employees, customers, suppliers, lenders, community impact, "
        "outlook, and risks."
    ),
}


def get_source_description(source):
    """Look up source metadata by filename, regardless of its stored path."""
    return SOURCE_DESCRIPTIONS.get(Path(source).name, "")
