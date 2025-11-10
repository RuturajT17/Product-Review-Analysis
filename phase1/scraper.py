"""
Review Scraper for Flipkart Product Reviews
Scrapes customer reviews from Flipkart product pages with pagination support.
"""

import time
import json
import csv
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup
import pandas as pd


class FlipkartReviewScraper:
    """Scraper for extracting customer reviews from Flipkart product pages."""
    
    def __init__(self, product_url):
        """
        Initialize the scraper with product URL.
        
        Args:
            product_url (str): Flipkart product review URL
        """
        self.product_url = product_url
        self.reviews = []
        self.driver = None
        
    def setup_driver(self):
        """Setup Chrome WebDriver with appropriate options."""
        options = webdriver.ChromeOptions()
        options.add_argument('--start-maximized')
        options.add_argument('--disable-blink-features=AutomationControlled')
        options.add_experimental_option("excludeSwitches", ["enable-automation"])
        options.add_experimental_option('useAutomationExtension', False)
        
        # Initialize driver
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=options)
        self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
    def scrape_reviews(self, max_reviews=400, max_pages=100, get_unique=True):
        """
        Scrape reviews from the product page with pagination support.
        
        Args:
            max_reviews (int): Target number of UNIQUE reviews to scrape (default: 400)
            max_pages (int): Maximum number of pages to scrape (default: 100)
            get_unique (bool): If True, continue until max_reviews unique reviews found
            
        Returns:
            list: List of review dictionaries
        """
        self.setup_driver()
        
        try:
            print(f"Starting to scrape reviews from: {self.product_url}")
            print(f"Target: {max_reviews} {'unique' if get_unique else 'total'} reviews")
            self.driver.get(self.product_url)
            
            # Wait for page to load
            time.sleep(3)
            
            page_count = 0
            seen_comments = set()  # Track unique comments
            consecutive_no_new = 0  # Track consecutive pages with no new reviews
            
            while page_count < max_pages:
                # Check if we have enough unique reviews
                if get_unique:
                    unique_count = len(seen_comments)
                    if unique_count >= max_reviews:
                        print(f"\n✓ Reached target of {max_reviews} unique reviews!")
                        break
                else:
                    if len(self.reviews) >= max_reviews:
                        break
                
                page_count += 1
                print(f"\nScraping page {page_count}...")
                
                # Wait for reviews to load
                try:
                    WebDriverWait(self.driver, 10).until(
                        EC.presence_of_element_located((By.CLASS_NAME, "cPHDOP"))
                    )
                except TimeoutException:
                    print("Timeout waiting for reviews to load")
                    break
                
                # Parse page content
                soup = BeautifulSoup(self.driver.page_source, 'html.parser')
                
                # Track count before extraction
                before_count = len(seen_comments) if get_unique else len(self.reviews)
                
                # Extract reviews from current page
                page_reviews = self._extract_reviews_from_page(soup, seen_comments if get_unique else None)
                
                # Track count after extraction
                after_count = len(seen_comments) if get_unique else len(self.reviews)
                
                if get_unique:
                    unique_count = len(seen_comments)
                    new_found = after_count - before_count
                    print(f"Total reviews scraped: {len(self.reviews)} | Unique: {unique_count} | New on this page: {new_found}")
                else:
                    print(f"Total reviews scraped so far: {len(self.reviews)}")
                
                # If no new reviews found, increment counter
                if after_count == before_count:
                    consecutive_no_new += 1
                    print(f"No new reviews found on this page (consecutive: {consecutive_no_new})")
                    
                    # If we've seen no new reviews for 5 consecutive pages, stop
                    if consecutive_no_new >= 5:
                        print("\n⚠ No new reviews found for 5 consecutive pages. Stopping.")
                        break
                else:
                    consecutive_no_new = 0  # Reset counter
                
                # Try to navigate to next page
                if not self._go_to_next_page():
                    print("No more pages available")
                    break
                
                time.sleep(2)  # Be respectful to the server
            
            if get_unique:
                print(f"\n✓ Successfully scraped {len(self.reviews)} total reviews ({len(seen_comments)} unique)")
            else:
                print(f"\n✓ Successfully scraped {len(self.reviews)} reviews")
            
            return self.reviews[:max_reviews] if not get_unique else self.reviews
            
        except Exception as e:
            print(f"Error during scraping: {str(e)}")
            return self.reviews
        
        finally:
            if self.driver:
                self.driver.quit()
    
    def _extract_reviews_from_page(self, soup, seen_comments=None):
        """
        Extract review data from the current page.
        
        Args:
            soup: BeautifulSoup object of the page
            seen_comments: Set to track unique comments (None to disable uniqueness check)
            
        Returns:
            list: Reviews extracted from this page
        """
        # Find all review containers
        review_containers = soup.find_all('div', class_='cPHDOP')
        page_reviews = []
        
        for container in review_containers:
            try:
                review_data = {}
                
                # Extract rating
                rating_div = container.find('div', class_='XQDdHH')
                if rating_div:
                    review_data['rating'] = rating_div.text.strip()
                else:
                    review_data['rating'] = 'N/A'
                
                # Extract review title/summary
                title_div = container.find('p', class_='z9E0IG')
                if title_div:
                    review_data['title'] = title_div.text.strip()
                else:
                    review_data['title'] = ''
                
                # Extract review text/comment
                comment_div = container.find('div', class_='ZmyHeo')
                if comment_div:
                    # Get all text, including from nested divs
                    review_text = comment_div.get_text(separator=' ', strip=True)
                    review_data['comment'] = review_text
                else:
                    review_data['comment'] = ''
                
                # Extract reviewer name
                name_div = container.find('p', class_='_2NsDsF')
                if name_div:
                    review_data['reviewer_name'] = name_div.text.strip()
                else:
                    review_data['reviewer_name'] = 'Anonymous'
                
                # Extract review date
                date_elements = container.find_all('p', class_='_2NsDsF')
                if len(date_elements) > 1:
                    review_data['date'] = date_elements[1].text.strip()
                else:
                    review_data['date'] = 'N/A'
                
                # Extract helpful votes if available
                helpful_div = container.find('div', class_='_2ZibVB')
                if helpful_div:
                    review_data['helpful_votes'] = helpful_div.text.strip()
                else:
                    review_data['helpful_votes'] = '0'
                
                # Only add if comment is not empty
                if review_data['comment']:
                    # Check for uniqueness if tracking
                    if seen_comments is not None:
                        comment_key = review_data['comment'].lower().strip()
                        if comment_key not in seen_comments:
                            seen_comments.add(comment_key)
                            self.reviews.append(review_data)
                            page_reviews.append(review_data)
                    else:
                        self.reviews.append(review_data)
                        page_reviews.append(review_data)
                    
            except Exception as e:
                print(f"Error extracting review: {str(e)}")
                continue
        
        return page_reviews
    
    def _go_to_next_page(self):
        """
        Navigate to the next page of reviews.
        
        Returns:
            bool: True if successfully navigated to next page, False otherwise
        """
        try:
            # Method 1: Try clicking the "Next" button
            next_buttons = self.driver.find_elements(By.XPATH, "//a[contains(@class, '_1LKTO3')]")
            
            for button in next_buttons:
                button_text = button.text.strip()
                if 'Next' in button_text or '›' in button_text or 'NEXT' in button_text.upper():
                    # Scroll to button
                    self.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
                    time.sleep(1)
                    
                    # Try clicking with JavaScript if regular click fails
                    try:
                        button.click()
                    except:
                        self.driver.execute_script("arguments[0].click();", button)
                    
                    time.sleep(3)  # Wait longer for page to load
                    return True
            
            # Method 2: Find and click next page number
            # Look for pagination links
            page_links = self.driver.find_elements(By.XPATH, "//nav//a[@class='_1LKTO3']")
            
            if page_links:
                for link in page_links:
                    try:
                        link_text = link.text.strip()
                        # Check if it's a number and not the current page
                        if link_text.isdigit():
                            # Check if it's not the active page
                            classes = link.get_attribute('class')
                            if 'ge-selected' not in classes and '_2Xp0TH' not in classes:
                                self.driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", link)
                                time.sleep(1)
                                try:
                                    link.click()
                                except:
                                    self.driver.execute_script("arguments[0].click();", link)
                                time.sleep(3)
                                return True
                    except:
                        continue
            
            # Method 3: Use URL parameter to navigate
            current_url = self.driver.current_url
            if 'page=' in current_url:
                # Extract current page number and increment
                import re
                match = re.search(r'page=(\d+)', current_url)
                if match:
                    current_page = int(match.group(1))
                    next_url = re.sub(r'page=\d+', f'page={current_page + 1}', current_url)
                    self.driver.get(next_url)
                    time.sleep(3)
                    return True
            else:
                # Add page parameter to URL
                separator = '&' if '?' in current_url else '?'
                next_url = f"{current_url}{separator}page=2"
                self.driver.get(next_url)
                time.sleep(3)
                return True
            
            return False
            
        except Exception as e:
            print(f"Error navigating to next page: {str(e)}")
            return False
    
    def save_to_csv(self, filename='reviews.csv'):
        """
        Save scraped reviews to CSV file.
        
        Args:
            filename (str): Output CSV filename
        """
        if not self.reviews:
            print("No reviews to save")
            return
        
        df = pd.DataFrame(self.reviews)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"✓ Saved {len(self.reviews)} reviews to {filename}")
    
    def save_to_json(self, filename='reviews.json'):
        """
        Save scraped reviews to JSON file.
        
        Args:
            filename (str): Output JSON filename
        """
        if not self.reviews:
            print("No reviews to save")
            return
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.reviews, f, ensure_ascii=False, indent=2)
        print(f"✓ Saved {len(self.reviews)} reviews to {filename}")


def main():
    """Main function to demonstrate scraper usage."""
    
    # Flipkart product URL
    product_url = "https://www.flipkart.com/noise-colorfit-icon-2-1-8-display-bluetooth-calling-ai-voice-assistant-smartwatch/product-reviews/itm6832a8732a227?pid=SMWGRFRYRKTTDZVJ&lid=LSTSMWGRFRYRKTTDZVJBGGVED&marketplace=FLIPKART"
    
    # Initialize scraper
    scraper = FlipkartReviewScraper(product_url)
    
    # Scrape reviews (400 UNIQUE reviews, will scrape as many pages as needed)
    reviews = scraper.scrape_reviews(max_reviews=400, max_pages=100, get_unique=True)
    
    # Save to both formats
    scraper.save_to_csv('reviews.csv')
    scraper.save_to_json('reviews.json')
    
    # Display summary
    print(f"\n{'='*50}")
    print(f"SCRAPING SUMMARY")
    print(f"{'='*50}")
    print(f"Total reviews scraped: {len(reviews)}")
    if reviews:
        print(f"\nSample review:")
        print(f"Rating: {reviews[0].get('rating', 'N/A')}")
        print(f"Title: {reviews[0].get('title', 'N/A')}")
        print(f"Comment: {reviews[0].get('comment', 'N/A')[:100]}...")


if __name__ == "__main__":
    main()
