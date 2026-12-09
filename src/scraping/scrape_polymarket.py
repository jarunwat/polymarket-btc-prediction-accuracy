"""Automated Polymarket daily 'Bitcoin above [Price] on [Date]?' contract scraper."""

from datetime import datetime, timedelta
from pathlib import Path
import os
import re
import time
from openpyxl import Workbook, load_workbook
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_OUTPUT_PATH = BASE_DIR / "data" / "raw" / "polymarket_btc_data.xlsx"

MONTHS = {
    "january": "January", "february": "February", "march": "March",
    "april": "April", "may": "May", "june": "June",
    "july": "July", "august": "August", "september": "September",
    "october": "October", "november": "November", "december": "December",
}

MONTHS_NUM = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def find_chrome() -> str | None:
    """Locate Chrome executable on Windows."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expanduser(r"~\AppData\Local\Google\Chrome\Application\chrome.exe"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def detect_month(url: str, title: str = "") -> str:
    """Infer English month name from event URL or page title."""
    for month_en, month_label in MONTHS.items():
        if month_en in url.lower() or month_en in title.lower():
            return month_label
    return "Unknown"


def generate_daily_urls(
    base_prefix: str = "https://polymarket.com/event/bitcoin-above-on-",
    start_date: datetime = datetime(2026, 4, 10),
    end_date: datetime = datetime(2025, 9, 1),
) -> list[str]:
    """Generate daily Polymarket event URLs in reverse chronological order."""
    urls = []
    current = start_date
    while current >= end_date:
        urls.append(f"{base_prefix}{current.strftime('%B').lower()}-{current.day}")
        current -= timedelta(days=1)
    return urls


def scrape_single_url(driver: webdriver.Chrome, url: str, fallback_date: str) -> list[dict]:
    """Scrape all sub-market strike targets, volumes, and resolved outcomes from one event page."""
    driver.get(url)
    time.sleep(8)

    try:
        market_title = driver.find_element(By.CSS_SELECTOR, "h1").text.strip()
    except Exception:
        market_title = "Unknown Market"

    month = detect_month(url, market_title)
    parts = url.split("-")
    month_str = parts[-2].lower() if len(parts) >= 2 else ""
    day_str = parts[-1] if parts else ""
    year_str = "2025" if month_str in {"september", "october", "november", "december"} else "2026"

    if month_str in MONTHS_NUM and day_str.isdigit():
        event_date = f"{int(day_str):02d}/{MONTHS_NUM[month_str]}/{year_str}"
    else:
        event_date = fallback_date

    body_text = driver.find_element(By.TAG_NAME, "body").text
    main_vol_match = re.search(r"\$([\d,]+(?:\.\d+)?)\s*Vol\.", body_text)
    if not main_vol_match:
        return []

    main_vol_num = int(main_vol_match.group(1).replace(",", "").split(".")[0])
    if main_vol_num < 50000:
        return []

    lines = body_text.split("\n")
    day_data = []

    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if re.match(r"^\d{1,3}(?:,\d{3})+$", line):
            price_target = line.replace(",", "")
            opt_vol = ""
            opt_outcome = ""

            for j in range(1, 6):
                if i + j >= len(lines):
                    break
                next_line = lines[i + j].strip()
                if "Vol." in next_line and not opt_vol:
                    v_match = re.search(r"\$([\d,]+(?:\.\d+)?)", next_line)
                    if v_match:
                        opt_vol = "$" + v_match.group(1)
                if next_line in {"Yes", "No"} and not opt_outcome:
                    opt_outcome = next_line

            if price_target and opt_vol and opt_outcome:
                day_data.append({
                    "Date": event_date,
                    "Month": month,
                    "title": market_title,
                    "Price Target (USD)": price_target,
                    "Status": opt_outcome,
                    "Volume (Polymarket)": opt_vol,
                })

    return day_data


def save_to_excel(rows: list[dict], output_path: Path = RAW_OUTPUT_PATH) -> None:
    """Append scraped Polymarket contracts to an Excel workbook."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        wb = load_workbook(output_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.append(["Date", "Month", "ID", "Price Target (USD)", "Status", "Volume (Polymarket)"])

    start_row = ws.max_row + 1
    existing_count = max(ws.max_row - 1, 0)

    for idx, row_data in enumerate(rows, start=1):
        excel_row = start_row + idx - 1
        id_num = existing_count + idx
        ws.cell(row=excel_row, column=1).value = row_data["Date"]
        ws.cell(row=excel_row, column=2).value = row_data["Month"]
        ws.cell(row=excel_row, column=3).value = f"{row_data['title']}{str(id_num).zfill(4)}"
        ws.cell(row=excel_row, column=4).value = row_data["Price Target (USD)"]
        ws.cell(row=excel_row, column=5).value = row_data["Status"]
        ws.cell(row=excel_row, column=6).value = row_data["Volume (Polymarket)"]

    wb.save(output_path)


def main() -> None:
    fallback_date = datetime.now().strftime("%d/%m/%Y")
    options = webdriver.ChromeOptions()
    chrome_path = find_chrome()
    if chrome_path:
        options.binary_location = chrome_path
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument("--window-size=1920,1080")

    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

    all_urls = generate_daily_urls()
    all_rows: list[dict] = []
    try:
        for idx, url in enumerate(all_urls, 1):
            print(f"[{idx}/{len(all_urls)}] Scraping {url}")
            rows = scrape_single_url(driver, url, fallback_date)
            all_rows.extend(rows)
    finally:
        driver.quit()

    save_to_excel(all_rows)
    print(f"Saved {len(all_rows)} rows to {RAW_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
