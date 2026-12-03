"""
step1_scrape_faculty.py
-----------------------
STEP 1: Collect faculty research information from RPI's public faculty directory
(https://faculty.rpi.edu) and save it as a table (a pandas DataFrame).

How to run (from the project folder):
    python step1_scrape_faculty.py              # scrape every department in settings.py
    python step1_scrape_faculty.py --limit 3    # quick test: only 3 professors per department

Output:
    data/faculty.csv  (one row per professor)

How it works:
    1. Open each department's page, e.g. https://faculty.rpi.edu/departments/computer-science
    2. Collect the link to every professor's profile on that page (and on page 2, 3, ...)
    3. Open each profile and pull out the name, department, "About" text,
       "Research" text, and publication titles
    4. Save everything into one DataFrame and write it to data/faculty.csv

Being polite: the scraper checks RPI's robots.txt rules, identifies itself,
and waits between requests (see SECONDS_BETWEEN_REQUESTS in settings.py).
"""

import argparse
import time
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

import settings

# Tells RPI's server who is making the requests.
HEADERS = {"User-Agent": "RPI-Research-Finder (student class project)"}

# Links on faculty.rpi.edu that look like "faculty.rpi.edu/<something>" but are NOT
# professor profiles (they're menus and site pages), so we skip them.
NOT_PROFILE_PAGES = {
    "search", "departments", "centers", "saml", "taxonomy", "node", "user",
    "sites", "core", "themes", "modules", "contact", "home",
}

# Safety limit so a broken "next page" link can't make the scraper loop forever.
MAX_PAGES_PER_DEPARTMENT = 20


# ---------------------------------------------------------------------------
# Downloading pages
# ---------------------------------------------------------------------------

def load_robots_rules():
    """Read faculty.rpi.edu/robots.txt, the site's rules for automated visitors."""
    rules = robotparser.RobotFileParser()
    rules.set_url(settings.FACULTY_SITE + "/robots.txt")
    try:
        rules.read()
        return rules
    except Exception:
        print("Note: couldn't read robots.txt, continuing carefully.")
        return None


def download_page(session, url, robots_rules):
    """Download one web page and return it as a BeautifulSoup object (or None if it fails)."""
    if robots_rules is not None and not robots_rules.can_fetch(HEADERS["User-Agent"], url):
        print(f"  Skipped (robots.txt doesn't allow it): {url}")
        return None

    try:
        response = session.get(url, headers=HEADERS, timeout=20)
        response.raise_for_status()  # turns errors like "404 Not Found" into an exception
    except requests.RequestException as error:
        print(f"  Could not download {url}: {error}")
        return None
    finally:
        time.sleep(settings.SECONDS_BETWEEN_REQUESTS)  # wait before the next request

    return BeautifulSoup(response.text, "html.parser")


# ---------------------------------------------------------------------------
# Finding professor profile links on a department page
# ---------------------------------------------------------------------------

def is_profile_link(full_url):
    """Profile pages look like https://faculty.rpi.edu/first-last (exactly one word after the slash)."""
    parsed = urlparse(full_url)
    if parsed.netloc != urlparse(settings.FACULTY_SITE).netloc:
        return False  # a link to some other website
    if parsed.query:
        return False  # links with "?..." are filters or page numbers, not profiles

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) != 1:
        return False  # e.g. /departments/computer-science has two parts

    page_name = path_parts[0]
    return page_name not in NOT_PROFILE_PAGES and "." not in page_name  # "." skips files like robots.txt


def find_profile_links(page):
    """Return the set of every professor profile URL on a page."""
    links = set()
    for link in page.find_all("a", href=True):
        full_url = urljoin(settings.FACULTY_SITE + "/", link["href"]).split("#")[0].rstrip("/")
        if is_profile_link(full_url):
            links.add(full_url)
    return links


def get_department_profile_links(session, department, robots_rules):
    """Go through page 1, 2, 3, ... of a department listing and collect all profile links."""
    department_url = f"{settings.FACULTY_SITE}/departments/{department}"
    all_links = set()

    for page_number in range(MAX_PAGES_PER_DEPARTMENT):
        # The site numbers pages from 0: the first page has no "?page=", the second is "?page=1".
        url = department_url if page_number == 0 else f"{department_url}?page={page_number}"
        page = download_page(session, url, robots_rules)
        if page is None:
            break

        new_links = find_profile_links(page) - all_links
        if not new_links:
            break  # this page added no new professors, so we've reached the end
        all_links.update(new_links)

        if not has_next_page(page, page_number + 1):
            break  # no link to the next page, so this was the last one

    return sorted(all_links)


def has_next_page(page, next_page_number):
    """Check whether the page has a link to the next page of the listing (e.g. "?page=1")."""
    for link in page.find_all("a", href=True):
        if f"page={next_page_number}" in link["href"] and "search" not in link["href"]:
            return True
    return False


# ---------------------------------------------------------------------------
# Reading one professor's profile page
# ---------------------------------------------------------------------------

def text_under_heading(heading):
    """Collect all the text after a heading, up to the next heading of the same level.

    A profile page has sections like:
        <h2>About</h2>        ...biography...
        <h2>Research</h2>     ...focus areas...
        <h2>Publications</h2> ...paper titles...
    This walks forward through the page from one <h2> and stops at the next one.
    """
    pieces = []
    for element in heading.next_elements:
        if isinstance(element, Tag) and element.name in ("h2", "footer"):
            break  # reached the next section (or the bottom of the page)
        if not isinstance(element, NavigableString) or isinstance(element, Comment):
            continue
        if heading in element.parents:
            continue  # skip the heading's own words
        if element.parent.name in ("script", "style"):
            continue  # skip code that isn't visible on the page
        text = element.strip()
        if text == "Back to top":
            break
        if text:
            pieces.append(text)
    return " ".join(pieces)


def link_texts_under_heading(heading):
    """Collect the text of each link in a section. Used for publication titles, which are links."""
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
    """Find the <h2> heading with this name. If several match, use the one with the most text after it."""
    matches = [h for h in page.find_all("h2") if h.get_text(strip=True).lower() == section_name.lower()]
    if not matches:
        return None
    return max(matches, key=lambda h: len(text_under_heading(h)))


def find_department_name(page, name_heading):
    """The department is a link (to /departments/...) shown right under the professor's name.

    We only look between the name and the first section heading, so we never pick up
    a department link from the page footer by mistake.
    """
    if name_heading is None:
        return ""
    for tag in name_heading.find_all_next(["a", "h2", "footer"]):
        if tag.name in ("h2", "footer"):
            break  # reached the About section or the footer without finding a department
        path_parts = [p for p in urlparse(urljoin(settings.FACULTY_SITE + "/", tag.get("href", ""))).path.split("/") if p]
        if len(path_parts) == 2 and path_parts[0] == "departments":
            return tag.get_text(strip=True)
    return ""


def main_page_text(page):
    """Backup plan: if a profile has no About/Research sections, take all the main text instead."""
    main = page.find("main") or page.body or page
    for tag in main.find_all(["nav", "header", "footer", "script", "style"]):
        tag.decompose()
    return " ".join(main.get_text(" ").split())


def read_profile(page, profile_url, department_slug):
    """Turn one profile page into a dictionary (which becomes one row of the DataFrame)."""
    name_heading = page.find("h1")
    name = name_heading.get_text(strip=True) if name_heading else ""

    about_heading = find_section(page, "About")
    research_heading = find_section(page, "Research")
    publications_heading = find_section(page, "Publications")

    about = text_under_heading(about_heading) if about_heading else ""
    research = text_under_heading(research_heading) if research_heading else ""
    publications = link_texts_under_heading(publications_heading) if publications_heading else []

    if not about and not research:
        about = main_page_text(page)  # page uses a different layout; keep its text anyway

    return {
        "name": name,
        "department": find_department_name(page, name_heading),
        "profile_url": profile_url,
        "about": about,
        "research": research,
        # Publication titles are joined into one string with " | " between them.
        "publications": " | ".join(publications),
        "listed_under": department_slug,  # which department page we found them on
    }


# ---------------------------------------------------------------------------
# Main program
# ---------------------------------------------------------------------------

def scrape(limit=None):
    session = requests.Session()  # reuses one connection, which is faster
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
                continue  # a professor can be listed in more than one department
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

    # Clean up: drop rows with no name or no text at all, since they can't be searched.
    has_text = (faculty["about"].str.len() + faculty["research"].str.len() + faculty["publications"].str.len()) > 0
    faculty = faculty[(faculty["name"] != "") & has_text]
    # If the department link wasn't found, use the department page we found them on.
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
