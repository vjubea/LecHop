"""
Scraper for Carleton University course schedule using Selenium
Works with authenticated session - make sure you're logged into central.carleton.ca first
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import Select
import pandas as pd
import time
import re

def scrape_courses_selenium(url: str, wait_time: int = 10):
    """
    Scrape course data using Selenium
    
    Args:
        url: The URL to scrape (should be the course schedule page)
        wait_time: Time to wait for page elements to load
    
    Returns:
        DataFrame with course information
    """
    
    print("Starting Selenium WebDriver...")
    print("NOTE: Make sure you're logged into central.carleton.ca in your browser first!")
    print("=" * 80)
    
    # Initialize the Chrome driver (you can change to Firefox if needed)
    # Using Chrome with existing profile to maintain login session
    options = webdriver.ChromeOptions()
    # Add option to use existing Chrome profile (optional)
    # options.add_argument("user-data-dir=/path/to/your/chrome/profile")
    
    driver = webdriver.Chrome(options=options)
    
    try:
        # Navigate to the URL
        print(f"\nNavigating to: {url}")
        driver.get(url)
        
        # Wait a bit for the page to load
        time.sleep(3)
        
        # Save the page source for inspection
        with open('page_source.html', 'w', encoding='utf-8') as f:
            f.write(driver.page_source)
        print("Saved page source to 'page_source.html'")
        
        # Print the page title
        print(f"\nPage title: {driver.title}")
        
        # Wait for user to manually log in if needed
        print("\n" + "=" * 80)
        print("If you see a login page, please log in manually in the browser window.")
        print("Once logged in and you can see the course schedule page,")
        print("press ENTER here to continue...")
        print("=" * 80)
        input()
        
        # Save the authenticated page source
        with open('authenticated_page.html', 'w', encoding='utf-8') as f:
            f.write(driver.page_source)
        print("Saved authenticated page to 'authenticated_page.html'")
        
        # Now let's try to find and parse the course data
        courses = []
        
        # Look for tables containing course data
        tables = driver.find_elements(By.TAG_NAME, 'table')
        print(f"\nFound {len(tables)} tables on the page")
        
        # Try to find course rows
        # Common patterns: look for rows with course codes
        all_rows = driver.find_elements(By.TAG_NAME, 'tr')
        print(f"Found {len(all_rows)} table rows")
        
        course_pattern = re.compile(r'[A-Z]{4}\s*\d{4}')
        
        for idx, row in enumerate(all_rows):
            try:
                cells = row.find_elements(By.TAG_NAME, 'td')
                if not cells:
                    cells = row.find_elements(By.TAG_NAME, 'th')
                
                if len(cells) > 0:
                    row_text = [cell.text.strip() for cell in cells]
                    
                    # Check if any cell contains a course code
                    for i, text in enumerate(row_text):
                        if course_pattern.search(text):
                            # Found a course! Try to extract information
                            course_info = {
                                'course_code': text,
                                'all_data': ' | '.join(row_text)
                            }
                            
                            # Try to identify other fields
                            # This will need adjustment based on actual structure
                            if len(row_text) > i + 1:
                                course_info['field_1'] = row_text[i + 1] if i + 1 < len(row_text) else ''
                            if len(row_text) > i + 2:
                                course_info['field_2'] = row_text[i + 2] if i + 2 < len(row_text) else ''
                            if len(row_text) > i + 3:
                                course_info['field_3'] = row_text[i + 3] if i + 3 < len(row_text) else ''
                            
                            courses.append(course_info)
                            print(f"Found course: {text}")
                            break
                            
            except Exception as e:
                continue
        
        print(f"\n\nTotal courses found: {len(courses)}")
        
        # Create DataFrame
        if courses:
            df = pd.DataFrame(courses)
            print("\nFirst few courses:")
            print(df.head(10))
            
            # Save to CSV
            output_file = 'carleton_courses_raw.csv'
            df.to_csv(output_file, index=False)
            print(f"\nSaved raw data to {output_file}")
            
            return df
        else:
            print("\nNo courses found. Check the HTML files to understand the page structure.")
            return pd.DataFrame()
            
    finally:
        # Keep browser open for inspection
        print("\n" + "=" * 80)
        print("Press ENTER to close the browser...")
        print("=" * 80)
        input()
        driver.quit()


def parse_course_times(time_str: str):
    """
    Parse time string to extract start and end times
    
    Args:
        time_str: String containing time information (e.g., "10:00 AM - 11:30 AM")
    
    Returns:
        Tuple of (start_time, end_time)
    """
    # Common patterns for time
    time_pattern = re.compile(r'(\d{1,2}:\d{2}\s*[AP]M)\s*-\s*(\d{1,2}:\d{2}\s*[AP]M)', re.IGNORECASE)
    match = time_pattern.search(time_str)
    
    if match:
        return match.group(1), match.group(2)
    return None, None


if __name__ == "__main__":
    print("Carleton University Course Schedule Scraper (Selenium)")
    print("=" * 80)
    
    # The URL from the user
    url = "https://central.carleton.ca/prod/bwysched.p_select_term_s?wsea_code=INT"
    
    # Run the scraper
    df = scrape_courses_selenium(url)
    
    if not df.empty:
        print("\n" + "=" * 80)
        print("SUCCESS! Data has been scraped.")
        print("Check 'carleton_courses_raw.csv' for the raw data.")
        print("You may need to further process the data to extract specific fields.")
        print("=" * 80)

