"""Step 1: scrape faculty profiles from faculty.rpi.edu into data/faculty.csv.

Usage:
    python step1_scrape_faculty.py              # all departments in settings.py
    python step1_scrape_faculty.py --limit 3    # quick test: 3 professors per department
"""

import argparse
import time
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

import settings

HEADERS = {"User-Agent": "RPI-Research-Finder (student class project)"}

# Top-level site pages that aren't profiles.
NOT_PROFILE_PAGES = {
    "search", "departments", "centers", "saml", "taxonomy", "node", "user",
    "sites", "core", "themes", "modules", "contact", "home",
}

# Stops runaway pagination.
MAX_PAGES_PER_DEPARTMENT = 20


def load_robots_rules():
    rules = robotparser.RobotFileParser()
    rules.set_url(settings.FACULTY_SITE + "/robots.txt")
    try:
        rules.read()
        return rules
    except Exception:
        print("Note: couldn't read robots.txt, continuing carefully.")
        return None


def download_page(session, url, robots_rules):
    """Return the page as BeautifulSoup, or None on failure."""
    if robots_rules is not None and not robots_rules.can_fetch(HEADERS["User-Agent"], url):
        print(f"  Skipped (robots.txt doesn't allow it): {url}")
        return None

    try:
        response = session.get(url, headers=HEADERS, timeout=20)
        response.raise_for_status()
    except requests.RequestException as error:
        print(f"  Could not download {url}: {error}")
        return None
    finally:
        time.sleep(settings.SECONDS_BETWEEN_REQUESTS)

    return BeautifulSoup(response.text, "html.parser")


def is_profile_link(full_url):
    """Profile URLs look like https://faculty.rpi.edu/first-last."""
    parsed = urlparse(full_url)
    if parsed.netloc != urlparse(settings.FACULTY_SITE).netloc:
        return False
    if parsed.query:
        return False

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) != 1:
        return False

    page_name = path_parts[0]
    return page_name not in NOT_PROFILE_PAGES and "." not in page_name  # skip files like robots.txt


def find_profile_links(page):
    links = set()
    for link in page.find_all("a", href=True):
        full_url = urljoin(settings.FACULTY_SITE + "/", link["href"]).split("#")[0].rstrip("/")
        if is_profile_link(full_url):
            links.add(full_url)
    return links


def get_department_profile_links(session, department, robots_rules):
    department_url = f"{settings.FACULTY_SITE}/departments/{department}"
    all_links = set()

    for page_number in range(MAX_PAGES_PER_DEPARTMENT):
        # Pages are numbered from 0; the first page has no ?page=.
        url = department_url if page_number == 0 else f"{department_url}?page={page_number}"
        page = download_page(session, url, robots_rules)
        if page is None:
            break

        new_links = find_profile_links(page) - all_links
        if not new_links:
            break
        all_links.update(new_links)

        if not has_next_page(page, page_number + 1):
            break

    return sorted(all_links)


def has_next_page(page, next_page_number):
    for link in page.find_all("a", href=True):
        if f"page={next_page_number}" in link["href"] and "search" not in link["href"]:
            return True
    return False


def text_under_heading(heading):
    """Return the text between this <h2> and the next one."""
    pieces = []
    for element in heading.next_elements:
        if isinstance(element, Tag) and element.name in ("h2", "footer"):
            break
        if not isinstance(element, NavigableString) or isinstance(element, Comment):
            continue
        if heading in element.parents:
            continue
        if element.parent.name in ("script", "style"):
            continue
        text = element.strip()
        if text == "Back to top":
            break
        if text:
            pieces.append(text)
    return " ".join(pieces)


def link_texts_under_heading(heading):
    """Return the link texts in a section (publication titles)."""
    titles = []
    for element in heading.next_elements:
        if isinstance(element, Tag) and element.name in ("h2", "footer"):
            break
        if isinstance(element, Tag) and element.name == "a":
            title = " ".join(element.get_text(" ").split())
            if title and not title.lower().startswith(("view all", "back to top")):
                titles.append(title)
    return titles


def find_section(page, section_name):
    """Find the <h2> with this name; if several match, use the one with the most text."""
    matches = [h for h in page.find_all("h2") if h.get_text(strip=True).lower() == section_name.lower()]
    if not matches:
        return None
    return max(matches, key=lambda h: len(text_under_heading(h)))


def find_department_name(page, name_heading):
    """Find the department link between the name and the first section heading."""
    if name_heading is None:
        return ""
    for tag in name_heading.find_all_next(["a", "h2", "footer"]):
        if tag.name in ("h2", "footer"):
            break
        path_parts = [p for p in urlparse(urljoin(settings.FACULTY_SITE + "/", tag.get("href", ""))).path.split("/") if p]
        if len(path_parts) == 2 and path_parts[0] == "departments":
            return tag.get_text(strip=True)
    return ""


def main_page_text(page):
    """Fallback for profiles without About/Research sections."""
    main = page.find("main") or page.body or page
    for tag in main.find_all(["nav", "header", "footer", "script", "style"]):
        tag.decompose()
    return " ".join(main.get_text(" ").split())


def read_profile(page, profile_url, department_slug):
    name_heading = page.find("h1")
    name = name_heading.get_text(strip=True) if name_heading else ""

    about_heading = find_section(page, "About")
    research_heading = find_section(page, "Research")
    publications_heading = find_section(page, "Publications")

    about = text_under_heading(about_heading) if about_heading else ""
    research = text_under_heading(research_heading) if research_heading else ""
    publications = link_texts_under_heading(publications_heading) if publications_heading else []

    if not about and not research:
        about = main_page_text(page)

    return {
        "name": name,
        "department": find_department_name(page, name_heading),
        "profile_url": profile_url,
        "about": about,
        "research": research,
        "publications": " | ".join(publications),
        "listed_under": department_slug,
    }


def scrape(limit=None):
    session = requests.Session()
    robots_rules = load_robots_rules()
    rows = []
    already_scraped = set()

    for department in settings.DEPARTMENTS:
        print(f"\nDepartment: {department}")
        profile_links = get_department_profile_links(session, department, robots_rules)
        print(f"  Found {len(profile_links)} profiles")
        if limit:
            profile_links = profile_links[:limit]

        for number, profile_url in enumerate(profile_links, start=1):
            if profile_url in already_scraped:
                continue  # listed in more than one department
            already_scraped.add(profile_url)

            page = download_page(session, profile_url, robots_rules)
            if page is None:
                continue
            row = read_profile(page, profile_url, department)
            rows.append(row)
            print(f"  [{number}/{len(profile_links)}] {row['name'] or '(no name found)'}")

    faculty = pd.DataFrame(rows, columns=[
        "name", "department", "profile_url", "about", "research", "publications", "listed_under",
    ])

    # Drop rows with no name or no text.
    has_text = (faculty["about"].str.len() + faculty["research"].str.len() + faculty["publications"].str.len()) > 0
    faculty = faculty[(faculty["name"] != "") & has_text]
    # Fall back to the listing department if none was found on the profile.
    missing = faculty["department"] == ""
    faculty.loc[missing, "department"] = (
        faculty.loc[missing, "listed_under"].str.replace("-", " ").str.title().str.replace(" And ", " and ")
    )
    faculty = faculty.reset_index(drop=True)

    settings.DATA_FOLDER.mkdir(exist_ok=True)
    faculty.to_csv(settings.FACULTY_FILE, index=False)

    print(f"\nSaved {len(faculty)} professors to {settings.FACULTY_FILE}")
    if len(faculty):
        print("\nProfessors per department:")
        print(faculty["department"].value_counts().to_string())
        empty_research = (faculty["research"] == "").sum()
        print(f"\nProfiles with no Research section: {empty_research} (their About text is still used)")
    return faculty


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape RPI faculty profiles into data/faculty.csv")
    parser.add_argument("--limit", type=int, default=None,
                        help="only scrape this many professors per department (for quick tests)")
    arguments = parser.parse_args()
    scrape(limit=arguments.limit)
