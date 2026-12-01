from playwright.sync_api import sync_playwright
import re
import sys
APPS = [
    "https://hitter-league-leaders.streamlit.app/",
    "https://pitcher-league-leaders.streamlit.app/",

    "https://compositedatabase.streamlit.app/",
    "https://compositedatabase2.streamlit.app/",

    "https://stat-correlation.streamlit.app/",
    "https://stat-trajectory.streamlit.app/",

    "http://warleaders.streamlit.app/",

    "https://custom-comparison.streamlit.app/",
    "https://custom-leaderboard.streamlit.app/",
    "https://soxsavant-database.streamlit.app/",
    "https://players-per-team.streamlit.app/",
    "https://custom-savant-page.streamlit.app/",
    "https://season-counter.streamlit.app/",
    "https://stat-filter.streamlit.app/",
    "https://league-yoy.streamlit.app/",
    "https://player-yoy.streamlit.app/",
    "https://streak-finder.streamlit.app/",
    "https://player-ranks.streamlit.app/"


]


def wake_app(page, url):
    print(f"Visiting {url}...")
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(5000)

        for frame in page.frames:
            btn = frame.get_by_role("button", name=re.compile("get this app back up", re.I))
            if btn.count() > 0 and btn.first.is_visible():
                print("  App was asleep -> clicking wake button...")
                btn.first.click()
                break
        else:
            print("  No wake button found.")

        page.wait_for_selector('[data-testid="stAppViewContainer"]', timeout=60000)
        page.wait_for_timeout(3000)
        print(f"  OK: {url}")
        return True
    except Exception as e:
        print(f"  FAILED {url}: {e}")
        return False

def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        results = [wake_app(page, app) for app in APPS]
        browser.close()
    if not all(results):
        sys.exit(1)