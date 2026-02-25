"""
Scraper for Carleton University course schedule
Extracts course codes, locations, start and end times into a pandas DataFrame
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from typing import List, Dict
import time

def scrape_course_schedule(term_code: str = None) -> pd.DataFrame:
    """
    Scrape course schedule from Carleton University
    
    Args:
        term_code: Optional term code (e.g., '202410' for Fall 2024)
    
    Returns:
        DataFrame with columns: course_code, location, start_time, end_time, days
    """
    
    # Base URL
    base_url = "https://central.carleton.ca/prod/bwysched.p_select_term_s?wsea_code=INT"
    
    # Start session
    session = requests.Session()
    
    # First, get the term selection page
    print("Fetching term selection page...")
    response = session.get(base_url)
    
    if response.status_code != 200:
        print(f"Error: Unable to fetch page (status code: {response.status_code})")
        return pd.DataFrame()
    
    # Parse the page to find available terms
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Save the HTML for inspection
    with open('term_page.html', 'w', encoding='utf-8') as f:
        f.write(soup.prettify())
    print("Saved term selection page to 'term_page.html' for inspection")
    
    # Look for term selection options
    term_select = soup.find('select', {'name': 'term_code'})
    if term_select:
        terms = term_select.find_all('option')
        print(f"\nAvailable terms ({len(terms)}):")
        for term in terms[:10]:  # Show first 10
            print(f"  {term.get('value')}: {term.text.strip()}")
        
        # Use the first available term if none specified
        if not term_code and terms:
            term_code = terms[0].get('value')
            print(f"\nUsing term: {term_code}")
    
    # If we have a term code, proceed to get subject selection
    if term_code:
        print(f"\nFetching subject selection page for term {term_code}...")
        subject_url = "https://central.carleton.ca/prod/bwysched.p_course_search"
        
        # Submit term selection
        term_data = {
            'term_code': term_code,
            'wsea_code': 'INT'
        }
        
        response = session.post(subject_url, data=term_data)
        
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Save for inspection
            with open('subject_page.html', 'w', encoding='utf-8') as f:
                f.write(soup.prettify())
            print("Saved subject selection page to 'subject_page.html' for inspection")
            
            # Look for subject selection
            subject_select = soup.find('select', {'name': 'subj_code'})
            if subject_select:
                subjects = subject_select.find_all('option')
                print(f"\nFound {len(subjects)} subjects")
                print("First 10 subjects:")
                for subj in subjects[:10]:
                    print(f"  {subj.get('value')}: {subj.text.strip()}")
    
    print("\n" + "="*60)
    print("Initial exploration complete. Check the HTML files to understand the structure.")
    print("="*60)
    
    return pd.DataFrame()


def parse_course_data(html_content: str) -> pd.DataFrame:
    """
    Parse course data from HTML content
    
    Args:
        html_content: HTML content containing course schedule
    
    Returns:
        DataFrame with course information
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    courses = []
    
    # This will need to be adjusted based on the actual HTML structure
    # Common patterns for course schedule tables
    
    # Try to find course tables
    tables = soup.find_all('table')
    
    for table in tables:
        rows = table.find_all('tr')
        
        for row in rows:
            cells = row.find_all(['td', 'th'])
            
            if len(cells) >= 4:  # Assuming at least 4 columns
                # Extract text from cells
                cell_texts = [cell.get_text(strip=True) for cell in cells]
                
                # Look for course code pattern (e.g., COMP 1405, MATH 1007)
                course_code_pattern = r'[A-Z]{4}\s*\d{4}'
                
                for i, text in enumerate(cell_texts):
                    if re.match(course_code_pattern, text):
                        course_info = {
                            'course_code': text,
                            'location': cell_texts[i+1] if i+1 < len(cell_texts) else '',
                            'time': cell_texts[i+2] if i+2 < len(cell_texts) else '',
                            'days': cell_texts[i+3] if i+3 < len(cell_texts) else ''
                        }
                        courses.append(course_info)
    
    return pd.DataFrame(courses)


if __name__ == "__main__":
    print("Carleton University Course Schedule Scraper")
    print("=" * 60)
    
    # Run the scraper
    df = scrape_course_schedule()
    
    if not df.empty:
        print(f"\nScraped {len(df)} courses")
        print("\nFirst few courses:")
        print(df.head())
        
        # Save to CSV
        output_file = 'carleton_courses.csv'
        df.to_csv(output_file, index=False)
        print(f"\nSaved to {output_file}")
    else:
        print("\nNo courses scraped yet. Check the HTML files to understand the structure.")
        print("You may need to manually navigate the website and provide specific parameters.")

