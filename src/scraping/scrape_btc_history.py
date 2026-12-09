"""Automated Investing.com Bitcoin historical OHLCV scraper."""

from pathlib import Path
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_OUTPUT_PATH = BASE_DIR / "data" / "raw" / "btc_historical.xlsx"
TARGET_URL = "https://www.investing.com/crypto/bitcoin/historical-data"


def scrape_btc_history(wait_seconds: int = 15, output_path: Path = RAW_OUTPUT_PATH) -> None:
    """Open Investing.com BTC historical table, pause for date range selection, and export to Excel."""
    options = Options()
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    driver = webdriver.Chrome(options=options)
    driver.maximize_window()

    try:
        driver.get(TARGET_URL)
        print(f"Select the target date range and click 'Apply' within {wait_seconds}s...")
        for remaining in range(wait_seconds, 0, -1):
            print(f"Waiting {remaining}s...", end="\r")
            time.sleep(1)

        time.sleep(3)
        data = []
        rows = driver.find_elements(By.XPATH, "//table//tbody/tr")
        for row in rows:
            cols = row.find_elements(By.TAG_NAME, "td")
            if len(cols) >= 7:
                date_text = cols[0].text.strip()
                if not date_text:
                    continue
                data.append({
                    "Date": date_text,
                    "Price": cols[1].text.strip(),
                    "Open": cols[2].text.strip(),
                    "High": cols[3].text.strip(),
                    "Low": cols[4].text.strip(),
                    "Vol.": cols[5].text.strip(),
                    "Change %": cols[6].text.strip(),
                })

        if data:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(data).to_excel(output_path, index=False)
            print(f"\nSaved {len(data)} rows to {output_path}")
        else:
            print("\nNo rows extracted from historical table.")
    finally:
        driver.quit()


if __name__ == "__main__":
    scrape_btc_history()
