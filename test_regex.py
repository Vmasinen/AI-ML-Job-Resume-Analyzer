#!/usr/bin/env python3
"""
Test script to debug regex patterns for job data extraction
"""

import re

# Sample job text that's causing issues
sample_text = """
Software Engineer at Website

We are looking for a talented Software Engineer to join our team. This role that may only be hired in the following locations: NC, AZ, FL, TX.

Requirements:
- Python
- JavaScript
- React
- Node.js
"""

print("🔍 Testing regex patterns on sample job text:")
print("=" * 50)
print(sample_text)
print("=" * 50)

# Test the improved regex patterns
print("\n🔍 Testing IMPROVED regex patterns:")

# Title pattern 1 - improved
title_match1 = re.search(r'^([A-Z][A-Za-z\s&]{3,50})\s+(?:at|with|for)', sample_text[:300], re.IGNORECASE)
print(f"Title pattern 1 (improved): {title_match1.group(1) if title_match1 else 'None'}")

# Title pattern 2 - improved
title_match2 = re.search(r'^([A-Z][A-Za-z\s&]{3,50})(?:developer|engineer|specialist|analyst|manager|lead|architect)', sample_text[:300], re.IGNORECASE)
print(f"Title pattern 2 (improved): {title_match2.group(1) if title_match2 else 'None'}")

# Title pattern 3 - fallback
title_match3 = re.search(r'^([A-Z][A-Za-z\s&]{3,50})', sample_text[:200])
print(f"Title pattern 3 (fallback): {title_match3.group(1) if title_match3 else 'None'}")

# Company pattern 1 - improved
company_match1 = re.search(r'(?:at|with)\s+([A-Z][A-Za-z\s&]{2,40})', sample_text[:1000], re.IGNORECASE)
print(f"Company pattern 1 (improved): {company_match1.group(1) if company_match1 else 'None'}")

# Company pattern 2 - fallback
company_match2 = re.search(r'([A-Z][A-Za-z\s&]{2,40})\s+(?:is|seeks|looking|hiring)', sample_text[:1000], re.IGNORECASE)
print(f"Company pattern 2 (fallback): {company_match2.group(1) if company_match2 else 'None'}")

# Location pattern 1 - improved
location_match1 = re.search(r'locations?:\s*([A-Z]{2}(?:\s*,\s*[A-Z]{2})*)', sample_text, re.IGNORECASE)
print(f"Location pattern 1 (improved): {location_match1.group(1) if location_match1 else 'None'}")

# Location pattern 2 - fallback
location_match2 = re.search(r'\(([A-Za-z\s,]{2,30})\)', sample_text)
print(f"Location pattern 2 (fallback): {location_match2.group(1) if location_match2 else 'None'}")

# Location pattern 3 - fallback
location_match3 = re.search(r'([A-Z]{2}|[A-Za-z\s,]{2,30})\s*(?:remote|hybrid|onsite)', sample_text, re.IGNORECASE)
print(f"Location pattern 3 (fallback): {location_match3.group(1) if location_match3 else 'None'}")

print("\n🔍 Testing EVEN MORE PRECISE patterns:")

# More precise title patterns
title_precise1 = re.search(r'^([A-Z][A-Za-z\s&]+?)\s+at\s+', sample_text, re.IGNORECASE)
print(f"Title precise 1: {title_precise1.group(1) if title_precise1 else 'None'}")

title_precise2 = re.search(r'^([A-Z][A-Za-z\s&]+?)\s+(?:at|with|for)\s+', sample_text, re.IGNORECASE)
print(f"Title precise 2: {title_precise2.group(1) if title_precise2 else 'None'}")

# More precise company patterns
company_precise1 = re.search(r'at\s+([A-Z][A-Za-z\s&]+?)(?:\s|$)', sample_text, re.IGNORECASE)
print(f"Company precise 1: {company_precise1.group(1) if company_precise1 else 'None'}")

company_precise2 = re.search(r'at\s+([A-Z][A-Za-z]+?)(?:\s|$|\n)', sample_text, re.IGNORECASE)
print(f"Company precise 2: {company_precise2.group(1) if company_precise2 else 'None'}")

print("\n🔍 Final extraction results:")
# Simulate the extraction logic with the most precise patterns
title_match = title_precise1 or title_precise2 or title_match1 or title_match2 or title_match3
company_match = company_precise1 or company_precise2 or company_match1 or company_match2
location_match = location_match1 or location_match2 or location_match3

extracted_title = (title_match.group(1) if title_match else "").strip()
extracted_company = (company_match.group(1) if company_match else "").strip()
extracted_location = (location_match.group(1) if location_match else "").strip()

print(f"   Title: '{extracted_title}'")
print(f"   Company: '{extracted_company}'")
print(f"   Location: '{extracted_location}'")
