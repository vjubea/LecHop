"""
Interactive scraper for Carleton University course schedule
This script will open a browser and wait for you to navigate to the course schedule page
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from bs4 import BeautifulSoup
import pandas as pd
import re
from datetime import datetime

def extract_course_data(html_content):
    """
    Extract course data from HTML content
    Specifically designed for Carleton's course schedule format
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    courses = []

    # Save the HTML for inspection
    with open('course_page.html', 'w', encoding='utf-8') as f:
        f.write(soup.prettify())
    print("Saved page HTML to 'course_page.html' for inspection")

    # Pattern to match course codes (e.g., COMP 1001, COMP 1005)
    course_code_pattern = re.compile(r'([A-Z]{4})\s*(\d{4})')

    # Pattern to match times (e.g., 10:05 - 11:25)
    time_pattern = re.compile(r'Time:\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})', re.IGNORECASE)

    # Pattern to match "Building: <name> Room: <number>"
    building_pattern = re.compile(r'Building:\s*(.+?)\s*Room:\s*(\S+)', re.IGNORECASE)

    # Pattern to match days (e.g., "Days: Tue Thu" or "Days: Wed Fri")
    days_pattern = re.compile(r'Days:\s*([A-Za-z\s]+?)\s*Time:', re.IGNORECASE)

    # Find all rows in tables
    rows = soup.find_all('tr')
    print(f"\nFound {len(rows)} rows in the page")

    current_course = None
    current_section = None
    current_title = None
    current_schedule = None
    current_link = ""

    # Process each row
    for row in rows:
        # Get all text from the row
        row_text = row.get_text(separator=' ', strip=True)

        # Look for course code in the row
        course_match = course_code_pattern.search(row_text)

        if course_match:
            # Check if this row contains a course code (not in a section info line)
            # We want to find course codes that are in links or table cells, not in text descriptions
            cells = row.find_all('td')
            for i, cell in enumerate(cells):
                cell_text = cell.get_text(strip=True)
                if course_code_pattern.match(cell_text):
                    # This is a course code cell
                    current_course = f"{course_match.group(1)} {course_match.group(2)}"
                    
                    # Extract the sub-page link for descriptions
                    current_link = ""
                    for a_tag in row.find_all('a', href=True):
                        if 'bwysched.p_display_course_s' in a_tag['href']:
                            current_link = "https://central.carleton.ca" + a_tag['href'] if a_tag['href'].startswith('/') else "https://central.carleton.ca/prod/" + a_tag['href']
                            break

                    # Try to find section in the same row
                    if i + 1 < len(cells):
                        current_section = cells[i + 1].get_text(strip=True)
                    else:
                        current_section = ''
                        
                    # Try to find title in the same row
                    if i + 2 < len(cells):
                        current_title = cells[i + 2].get_text(strip=True)
                    else:
                        current_title = ''
                        
                    # Try to find schedule type (Lecture, Tutorial, etc.) in the same row
                    if i + 4 < len(cells):
                        current_schedule = cells[i + 4].get_text(strip=True)
                    else:
                        current_schedule = ''
                    break

        # Look for "Meeting Date:" which indicates course details
        if 'Meeting Date:' in row_text and current_course:
            # This row contains the schedule information
            course_info = {
                'course_code': current_course,
                'section': current_section,
                'title': current_title,
                'schedule': current_schedule,
                'building': '',
                'room': '',
                'location': '',
                'start_time': '',
                'end_time': '',
                'days': '',
                'course_link': current_link,
                'description': ''
            }

            # Extract building and room
            building_match = building_pattern.search(row_text)
            if building_match:
                course_info['building'] = building_match.group(1).strip()
                course_info['room'] = building_match.group(2).strip()
                course_info['location'] = f"{course_info['building']} {course_info['room']}"

            # Extract time
            time_match = time_pattern.search(row_text)
            if time_match:
                course_info['start_time'] = time_match.group(1)
                course_info['end_time'] = time_match.group(2)

            # Extract days
            days_match = days_pattern.search(row_text)
            if days_match:
                course_info['days'] = days_match.group(1).strip()

            # Only add if we have at least some schedule information
            if course_info['start_time'] or course_info['building']:
                courses.append(course_info)
                print(f"Found: {course_info['course_code']} {course_info['section']} ({course_info['schedule']}) - {course_info['title']} - {course_info['location']} - {course_info['start_time']}-{course_info['end_time']} - {course_info['days']}")

    return courses


def main():
    print("=" * 80)
    print("Carleton University Course Schedule Scraper")
    print("=" * 80)
    print("\nThis script will:")
    print("1. Open a Chrome browser")
    print("2. Wait for you to navigate to the course schedule page")
    print("3. Extract course data when you're ready")
    print("\nMake sure you:")
    print("- Log into central.carleton.ca")
    print("- Navigate to the course schedule page")
    print("- Select the term and subject you want to scrape")
    print("=" * 80)
    
    input("\nPress ENTER to open the browser...")
    
    # Initialize Chrome driver
    options = webdriver.ChromeOptions()
    # Uncomment the next line to see the browser (not headless)
    # options.add_argument('--headless')
    
    driver = webdriver.Chrome(options=options)
    
    try:
        # Navigate to the initial URL
        print("\nOpening Carleton Central...")
        driver.get("https://central.carleton.ca/prod/bwysched.p_select_term_s?wsea_code=INT")
        
        print("\n" + "=" * 80)
        print("INSTRUCTIONS:")
        print("1. Log in if prompted")
        print("2. Select your term")
        print("3. Select your subject(s)")
        print("4. View the course schedule")
        print("5. Once you can see the course list, come back here and press ENTER")
        print("=" * 80)
        
        input("\nPress ENTER when you're on the course schedule page...")
        
        # Get the page source
        html_content = driver.page_source
        
        print("\nExtracting course data...")
        courses = extract_course_data(html_content)
        
        if courses:
            import time
            print(f"\nNavigating to individual course pages to extract descriptions for {len(courses)} courses...")
            for i, course in enumerate(courses):
                link = course.get('course_link', '')
                if link:
                    try:
                        driver.get(link)
                        time.sleep(0.5) # Polite delay to avoid firewall blocking
                        detail_soup = BeautifulSoup(driver.page_source, 'html.parser')
                        
                        text_parts = [p.strip() for p in detail_soup.get_text(separator='|||').split('|||') if p.strip()]
                        
                        desc_idx = -1
                        for idx, p in enumerate(text_parts):
                            if p == "Course Description:":
                                desc_idx = idx
                                break
                                
                        if desc_idx != -1:
                            desc_parts = []
                            for part in text_parts[desc_idx+1:]:
                                if part in ["Course Credit Value:", "Schedule Type:", "Status:", "Full Session Info:", "Section Information:", "Registration Term:"]:
                                    break
                                desc_parts.append(part)
                            
                            course['description'] = " ".join(desc_parts).replace('\n', ' ')
                    except Exception as e:
                        print(f"Error fetching description for {course['course_code']}: {e}")
                
                if (i+1) % 10 == 0 or (i+1) == len(courses):
                    print(f"  Processed {i+1}/{len(courses)} descriptions...")

            # Create DataFrame
            df = pd.DataFrame(courses)
            
            print(f"\n{'=' * 80}")
            print(f"Successfully extracted {len(courses)} courses!")
            print(f"{'=' * 80}")
            
            # Show first few courses
            print("\nFirst 10 courses:")
            display_cols = ['course_code', 'title', 'schedule', 'building', 'room', 'start_time', 'end_time', 'days', 'description']
            available_cols = [col for col in display_cols if col in df.columns]
            print(df[available_cols].head(10).to_string())

            # Save to CSV
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            csv_filename = f'carleton_courses_{timestamp}.csv'
            df.to_csv(csv_filename, index=False)
            print(f"\n✓ Saved to: {csv_filename}")

            # Also save a clean version without raw_data
            clean_cols = ['course_code', 'title', 'schedule', 'building', 'room', 'location', 'start_time', 'end_time', 'days', 'section', 'description', 'course_link']
            clean_cols = [col for col in clean_cols if col in df.columns]
            clean_df = df[clean_cols]
            clean_filename = f'carleton_courses_clean_{timestamp}.csv'
            clean_df.to_csv(clean_filename, index=False)
            print(f"✓ Saved clean version to: {clean_filename}")

            # Also save clean version as JSON for app backend
            json_filename = f'carleton_courses_clean_{timestamp}.json'
            clean_df.to_json(json_filename, orient='records', indent=4)
            print(f"✓ Saved JSON version to: {json_filename}")
            
            return df
        else:
            print("\n⚠ No courses found!")
            print("Check 'course_page.html' to see the page structure")
            print("You may need to adjust the scraping logic")
            return pd.DataFrame()
            
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()
        
    finally:
        print("\n" + "=" * 80)
        input("Press ENTER to close the browser...")
        driver.quit()


if __name__ == "__main__":
    df = main()
    
    if not df.empty:
        print("\n" + "=" * 80)
        print("✓ SUCCESS! Your course data has been saved.")
        print("=" * 80)

