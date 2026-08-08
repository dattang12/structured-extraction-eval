"""Synthetic (job_posting_text, gold_json) generator.

Design: **label first, then render.**  We sample a ground-truth record, then
render prose *from* it.  The label is therefore correct by construction.  The
opposite approach -- write text, then parse it into a label -- would only ever
measure how good the parser is, and any parser bug becomes a permanently wrong
gold label that the model is trained to reproduce.

Every renderer returns ``(text, patch)``.  The patch exists because surface form
sometimes *changes* the truth: rendering a salary as "up to $150k" means
salary_min genuinely is null, not 120000.

Usage:
    python src/generate_data.py --n 1500 --seed 42 --out data/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from typing import Any, Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from jobschema import FIELD_ORDER, canonicalize, validate  # noqa: E402

HOURS_PER_YEAR = 2080  # the annualization constant declared in SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# canonical name -> surface forms that may appear in the posting text.
# The variants are the whole point: the model must map "k8s" -> "Kubernetes".
SKILLS: dict[str, list[str]] = {
    "Python": ["Python", "python", "Python 3"],
    "JavaScript": ["JavaScript", "JS", "Javascript", "ES6"],
    "TypeScript": ["TypeScript", "TS", "Typescript"],
    "Java": ["Java", "Java 17", "Core Java"],
    "Go": ["Go", "Golang", "go"],
    "Rust": ["Rust", "rust"],
    "C++": ["C++", "CPP", "C/C++"],
    "C#": ["C#", "C Sharp"],
    "Ruby": ["Ruby", "ruby"],
    "PHP": ["PHP", "php"],
    "Swift": ["Swift", "SwiftUI"],
    "Kotlin": ["Kotlin", "kotlin"],
    "Scala": ["Scala"],
    "SQL": ["SQL", "sql", "ANSI SQL"],
    "PostgreSQL": ["PostgreSQL", "Postgres", "postgres", "PSQL"],
    "MySQL": ["MySQL", "mysql"],
    "MongoDB": ["MongoDB", "Mongo", "mongo"],
    "Redis": ["Redis", "redis"],
    "Elasticsearch": ["Elasticsearch", "ES", "ElasticSearch"],
    "Snowflake": ["Snowflake"],
    "Kafka": ["Kafka", "Apache Kafka"],
    "Spark": ["Spark", "Apache Spark", "PySpark"],
    "Airflow": ["Airflow", "Apache Airflow"],
    "dbt": ["dbt", "DBT"],
    "Docker": ["Docker", "docker", "containers"],
    "Kubernetes": ["Kubernetes", "K8s", "k8s"],
    "Terraform": ["Terraform", "terraform", "TF"],
    "AWS": ["AWS", "Amazon Web Services", "aws"],
    "Azure": ["Azure", "Microsoft Azure"],
    "GCP": ["GCP", "Google Cloud", "Google Cloud Platform"],
    "CI/CD": ["CI/CD", "CICD", "continuous integration"],
    "Linux": ["Linux", "linux", "UNIX"],
    "Git": ["Git", "git"],
    "React": ["React", "React.js", "ReactJS"],
    "Vue.js": ["Vue.js", "Vue", "VueJS"],
    "Angular": ["Angular", "AngularJS"],
    "Node.js": ["Node.js", "Node", "NodeJS"],
    "GraphQL": ["GraphQL", "graphql"],
    "Django": ["Django", "django"],
    "Flask": ["Flask"],
    "Rails": ["Rails", "Ruby on Rails", "RoR"],
    ".NET": [".NET", "dotnet", ".NET Core"],
    "HTML/CSS": ["HTML/CSS", "HTML and CSS", "HTML5/CSS3"],
    "PyTorch": ["PyTorch", "pytorch", "Torch"],
    "TensorFlow": ["TensorFlow", "TF", "Tensorflow"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit-Learn"],
    "Pandas": ["Pandas", "pandas"],
    "NLP": ["NLP", "natural language processing"],
    "Tableau": ["Tableau"],
    "Power BI": ["Power BI", "PowerBI"],
    "Excel": ["Excel", "Microsoft Excel", "advanced Excel"],
    "Figma": ["Figma"],
    "Salesforce": ["Salesforce", "SFDC"],
    "HubSpot": ["HubSpot", "Hubspot"],
    "SEO": ["SEO", "search engine optimization"],
    "Jira": ["Jira", "JIRA"],
    "Selenium": ["Selenium"],
    "Cypress": ["Cypress"],
}

# A role archetype bundles a coherent (titles, skills, pay band, seniority) set
# so postings read plausibly instead of asking for Figma and Kubernetes.
ROLES: list[dict[str, Any]] = [
    {
        "titles": ["Backend Engineer", "Backend Developer", "Server-Side Engineer"],
        "skills": ["Python", "Go", "PostgreSQL", "Redis", "Docker", "AWS", "SQL", "Kafka", "Django", "Linux"],
        "band": (110000, 190000),
        "skill_titles": {"Python Engineer": "Python", "Go Engineer": "Go", "Java Backend Engineer": "Java"},
    },
    {
        "titles": ["Frontend Engineer", "Frontend Developer", "UI Engineer"],
        "skills": ["JavaScript", "TypeScript", "React", "HTML/CSS", "GraphQL", "Node.js", "Vue.js", "Git"],
        "band": (100000, 175000),
        "skill_titles": {"React Developer": "React", "React Engineer": "React"},
    },
    {
        "titles": ["Full Stack Engineer", "Full-Stack Developer", "Software Engineer"],
        "skills": ["TypeScript", "React", "Node.js", "PostgreSQL", "AWS", "Docker", "Python", "GraphQL"],
        "band": (105000, 185000),
        "skill_titles": {},
    },
    {
        "titles": ["Data Engineer", "Analytics Engineer"],
        "skills": ["Python", "SQL", "Spark", "Airflow", "dbt", "Snowflake", "Kafka", "AWS", "PostgreSQL"],
        "band": (115000, 195000),
        "skill_titles": {"Spark Data Engineer": "Spark"},
    },
    {
        "titles": ["Data Scientist", "Applied Scientist"],
        "skills": ["Python", "SQL", "scikit-learn", "Pandas", "PyTorch", "Tableau", "Spark", "NLP"],
        "band": (120000, 200000),
        "skill_titles": {},
    },
    {
        "titles": ["Machine Learning Engineer", "ML Engineer", "MLOps Engineer"],
        "skills": ["Python", "PyTorch", "TensorFlow", "Kubernetes", "Docker", "AWS", "NLP", "Spark"],
        "band": (140000, 230000),
        "skill_titles": {},
    },
    {
        "titles": ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
        "skills": ["Kubernetes", "Terraform", "AWS", "Docker", "Linux", "Python", "CI/CD", "GCP", "Azure"],
        "band": (125000, 205000),
        "skill_titles": {"Kubernetes Platform Engineer": "Kubernetes"},
    },
    {
        "titles": ["Mobile Engineer", "iOS Engineer", "Android Engineer"],
        "skills": ["Swift", "Kotlin", "Git", "GraphQL", "TypeScript", "React"],
        "band": (110000, 185000),
        "skill_titles": {},
    },
    {
        "titles": ["Security Engineer", "Application Security Engineer"],
        "skills": ["Python", "Linux", "AWS", "Terraform", "Docker", "Kubernetes", "Go"],
        "band": (130000, 210000),
        "skill_titles": {},
    },
    {
        "titles": ["QA Engineer", "Test Automation Engineer", "SDET"],
        "skills": ["Selenium", "Cypress", "Python", "JavaScript", "CI/CD", "Jira", "SQL"],
        "band": (85000, 145000),
        "skill_titles": {},
    },
    {
        "titles": ["Data Analyst", "Business Intelligence Analyst"],
        "skills": ["SQL", "Excel", "Tableau", "Power BI", "Python", "Snowflake"],
        "band": (70000, 125000),
        "skill_titles": {},
    },
    {
        "titles": ["Product Manager", "Senior Product Manager", "Technical Product Manager"],
        "skills": ["SQL", "Jira", "Figma", "Excel"],
        "band": (115000, 195000),
        "skill_titles": {},
    },
    {
        "titles": ["Product Designer", "UX Designer", "Product Design Lead"],
        "skills": ["Figma", "HTML/CSS"],
        "band": (95000, 165000),
        "skill_titles": {},
    },
    {
        "titles": ["Growth Marketing Manager", "Demand Generation Manager"],
        "skills": ["SEO", "HubSpot", "Salesforce", "Excel", "SQL"],
        "band": (80000, 140000),
        "skill_titles": {},
    },
    {
        "titles": ["Account Executive", "Enterprise Sales Manager"],
        "skills": ["Salesforce", "HubSpot", "Excel"],
        "band": (75000, 135000),
        "skill_titles": {},
    },
    {
        "titles": [".NET Developer", "Enterprise Software Engineer"],
        "skills": [".NET", "C#", "Azure", "SQL", "MySQL", "Git", "CI/CD"],
        "band": (95000, 160000),
        "skill_titles": {"C# Developer": "C#"},
    },
]

SENIORITY = [
    ("", (0, 3)),
    ("Junior ", (0, 2)),
    ("Senior ", (5, 9)),
    ("Staff ", (8, 12)),
    ("Principal ", (10, 15)),
    ("Lead ", (6, 10)),
]

COMPANIES = [
    "Northwind Labs", "Acme Robotics", "Bluepeak", "Cobalt Systems", "Driftwood Analytics",
    "Everline", "Fathom AI", "Greyhound Digital", "Halcyon Health", "Ironclad Security",
    "Juniper Bio", "Kestrel Financial", "Lumen Retail", "Meridian Freight", "Nimbus Cloud",
    "Orchard Software", "Pinegrove", "Quarry Data", "Redshift Media", "Silverline Energy",
    "Tessellate", "Umbra Games", "Vantage Point Capital", "Waypoint Logistics", "Xenon Mobility",
    "Yellowbrick Foods", "Zephyr Networks", "Alder & Finch", "Brightpath Learning", "Copperline",
    "Delta Ridge", "Echo Valley Tech", "Foundry Nine", "Granite Peak", "Harborview",
]

LOCATIONS = [
    "San Francisco, CA", "New York, NY", "Austin, TX", "Seattle, WA", "Boston, MA",
    "Denver, CO", "Chicago, IL", "Los Angeles, CA", "Atlanta, GA", "Portland, OR",
    "Raleigh, NC", "Miami, FL", "Minneapolis, MN", "Pittsburgh, PA", "Salt Lake City, UT",
    "Toronto, Canada", "Vancouver, Canada", "London, United Kingdom", "Berlin, Germany",
    "Amsterdam, Netherlands", "Dublin, Ireland", "Sydney, Australia", "Remote, US",
]

INDUSTRY = [
    "fintech", "healthtech", "logistics", "e-commerce", "cybersecurity", "climate tech",
    "developer tools", "gaming", "edtech", "biotech", "insurance", "media",
]

BENEFITS = [
    "401(k) with 4% match", "unlimited PTO", "full medical, dental and vision",
    "annual learning stipend", "home office budget", "16 weeks parental leave",
    "equity in a fast-growing company", "commuter benefits", "wellness stipend",
    "quarterly team offsites",
]

EEO = [
    "We are an equal opportunity employer. All qualified applicants will receive consideration "
    "for employment without regard to race, color, religion, sex, or national origin.",
    "{company} is proud to be an Equal Opportunity Employer. We celebrate diversity and are "
    "committed to creating an inclusive environment for all employees.",
    "Applicants must be authorized to work in the United States. Visa sponsorship is not "
    "available for this position.",
]

SOFT_SKILLS = [
    "excellent written and verbal communication",
    "a bias toward action",
    "strong ownership mentality",
    "comfort with ambiguity",
    "the ability to mentor junior teammates",
    "strong collaboration skills",
]


# ---------------------------------------------------------------------------
# Field renderers -- each returns (text_fragment, label_patch)
# ---------------------------------------------------------------------------

Patch = dict[str, Any]


def render_salary(rng: random.Random, lo: int, hi: int) -> tuple[str, Patch]:
    """Render pay. Some phrasings legitimately erase one or both bounds."""
    style = rng.choices(
        ["range_full", "range_k", "range_dash", "single", "up_to", "starting",
         "hourly_range", "hourly_single", "vague", "none", "annually", "plus_equity"],
        weights=[16, 12, 8, 10, 6, 6, 5, 4, 8, 14, 6, 5],
    )[0]

    if style == "none":
        return "", {}
    if style == "vague":
        phrase = rng.choice([
            "Compensation is competitive and commensurate with experience.",
            "Salary: DOE.",
            "We offer a competitive salary package.",
            "Pay: negotiable based on experience.",
        ])
        return phrase, {"salary_min": None, "salary_max": None}

    if style in ("hourly_range", "hourly_single"):
        # Derive an hourly rate from the annual band so the numbers stay sane.
        rate_lo = max(15, round(lo / HOURS_PER_YEAR))
        rate_hi = max(rate_lo + 5, round(hi / HOURS_PER_YEAR))
        if style == "hourly_single":
            rate = rng.choice([rate_lo, rate_hi])
            txt = rng.choice([f"${rate}/hr", f"${rate} per hour", f"Rate: ${rate}/hour"])
            ann = rate * HOURS_PER_YEAR
            return txt, {"salary_min": ann, "salary_max": ann}
        txt = rng.choice([
            f"${rate_lo} - ${rate_hi} per hour",
            f"${rate_lo}-${rate_hi}/hr",
            f"Hourly rate: ${rate_lo} to ${rate_hi}",
        ])
        return txt, {"salary_min": rate_lo * HOURS_PER_YEAR, "salary_max": rate_hi * HOURS_PER_YEAR}

    if style == "single":
        val = rng.choice([lo, hi, (lo + hi) // 2])
        txt = rng.choice([
            f"Salary: ${val:,}", f"${val:,} per year", f"Base salary of ${val:,}",
            f"${val // 1000}K annually",
        ])
        return txt, {"salary_min": val, "salary_max": val}

    if style == "up_to":
        txt = rng.choice([f"Up to ${hi:,}", f"Earn up to ${hi // 1000}K", f"Salary up to ${hi:,}"])
        return txt, {"salary_min": None, "salary_max": hi}

    if style == "starting":
        txt = rng.choice([
            f"Starting at ${lo:,}", f"Salary starts at ${lo // 1000}K",
            f"${lo:,}+ depending on experience",
        ])
        return txt, {"salary_min": lo, "salary_max": None}

    if style == "range_k":
        txt = rng.choice([
            f"${lo // 1000}k - ${hi // 1000}k", f"${lo // 1000}K-${hi // 1000}K",
            f"{lo // 1000}k to {hi // 1000}k",
        ])
    elif style == "range_dash":
        txt = f"${lo:,}–${hi:,}"  # en dash
    elif style == "annually":
        txt = f"${lo:,} to ${hi:,} annually"
    elif style == "plus_equity":
        txt = f"Base: ${lo:,}-${hi:,} plus equity and bonus"
    else:
        txt = rng.choice([
            f"${lo:,} - ${hi:,}", f"Salary Range: ${lo:,} - ${hi:,}",
            f"Compensation: ${lo:,} - ${hi:,}",
        ])
    return txt, {"salary_min": lo, "salary_max": hi}


def render_years(rng: random.Random, lo: int, hi: int, allow_entry: bool = True) -> tuple[str, Patch]:
    """Render the experience requirement.

    ``allow_entry`` is off for senior titles: a posting that says "Principal
    Engineer" and "new grads welcome" is incoherent, and training on incoherent
    inputs just teaches the model noise.
    """
    styles = ["plus", "at_least", "range", "minimum", "entry", "none", "decade", "zero_range"]
    weights = [24, 12, 20, 8, 7, 18, 3, 8]
    if not allow_entry:
        keep = [i for i, s in enumerate(styles) if s not in ("entry", "zero_range")]
        styles = [styles[i] for i in keep]
        weights = [weights[i] for i in keep]
    style = rng.choices(styles, weights=weights)[0]
    if style == "none":
        return "", {"years_experience": None}
    if style == "entry":
        txt = rng.choice([
            "This is an entry-level role; new grads are encouraged to apply.",
            "Entry-level position - no prior industry experience required.",
            "New grads welcome!",
        ])
        return txt, {"years_experience": 0}
    if style == "decade":
        return "A decade of experience building production systems", {"years_experience": 10}
    if style == "zero_range":
        return rng.choice(["0-2 years of experience", "0 to 2 years experience"]), {"years_experience": 0}
    if style == "plus":
        return rng.choice([
            f"{lo}+ years of professional experience",
            f"{lo}+ years experience",
            f"{lo}+ yrs of relevant experience",
        ]), {"years_experience": lo}
    if style == "at_least":
        return rng.choice([
            f"At least {lo} years of hands-on experience",
            f"You have at least {lo} years in a similar role",
        ]), {"years_experience": lo}
    if style == "minimum":
        return f"Minimum of {lo} years of industry experience", {"years_experience": lo}
    return rng.choice([
        f"{lo}-{hi} years of experience",
        f"{lo} to {hi} years of relevant experience",
        f"{lo}–{hi} years in a similar role",
    ]), {"years_experience": lo}


def render_remote(rng: random.Random, kind: str | None, city: str | None) -> str:
    """Render the work arrangement.

    City-specific phrasings are only available when a city actually exists;
    otherwise we would emit "based out of our office", which reads as broken.
    """
    if kind is None:
        return ""
    place = city.split(",")[0] if city else None
    if kind == "remote":
        return rng.choice([
            "Fully remote.", "100% remote role.", "This position is remote.",
            "Remote (US-based).", "Work from anywhere in the US.", "Remote-first team.",
        ])
    if kind == "hybrid":
        generic = [
            "Hybrid schedule (some in-office days required).",
            f"Hybrid - {rng.choice([2, 3])} days per week in the office.",
            "This is a hybrid role.",
        ]
        if place is None:
            return rng.choice(generic)
        return rng.choice(generic + [
            f"Hybrid - {rng.choice([2, 3])} days per week in our {place} office.",
            f"This is a hybrid role based out of {place}.",
        ])
    generic = ["This is an in-office position, 5 days a week.", "Note: this role is not remote."]
    if place is None:
        return rng.choice(generic)
    return rng.choice(generic + [f"On-site in {place}.", f"Fully on-site at our {place} headquarters."])


def render_employment(rng: random.Random, kind: str | None) -> str:
    if kind is None:
        return ""
    return rng.choice({
        "full_time": ["Full-time", "Full Time, Permanent", "FT, salaried", "This is a full-time role."],
        "part_time": ["Part-time (20 hrs/week)", "Part Time", "Part-time, ~25 hours weekly"],
        "contract": ["6-month contract", "Contract (W2)", "12-month contract, extendable",
                     "Contract-to-hire", "This is a contract engagement."],
        "internship": ["Summer Internship", "Internship (12 weeks)", "Paid intern position"],
        "temporary": ["Temporary assignment", "Seasonal / temporary role", "Temp position, 3 months"],
    }[kind])


def skill_surface(rng: random.Random, canonical: str) -> str:
    return rng.choice(SKILLS[canonical])


# ---------------------------------------------------------------------------
# Posting layouts
# ---------------------------------------------------------------------------


def _bullets(items: list[str], rng: random.Random) -> str:
    marker = rng.choice(["- ", "* ", "• "])
    return "\n".join(marker + i for i in items)


def layout_structured(rng: random.Random, p: dict[str, Any]) -> str:
    """The canonical well-formed posting with section headers."""
    parts = [f"{p['title']}", f"{p['company_txt']}" if p["company_txt"] else ""]
    if p["loc_txt"]:
        parts.append(p["loc_txt"])
    meta = " | ".join(x for x in [p["employment_txt"], p["remote_txt"].rstrip(".")] if x)
    if meta:
        parts.append(meta)
    parts.append("")
    if p["about"]:
        parts += ["ABOUT THE ROLE", p["about"], ""]
    parts += ["RESPONSIBILITIES", _bullets(p["responsibilities"], rng), ""]
    reqs = list(p["req_lines"])
    if p["years_txt"]:
        reqs.insert(0, p["years_txt"])
    parts += ["REQUIREMENTS", _bullets(reqs, rng), ""]
    if p["nice_lines"]:
        parts += ["NICE TO HAVE", _bullets(p["nice_lines"], rng), ""]
    if p["salary_txt"]:
        parts += ["COMPENSATION", p["salary_txt"], ""]
    if p["benefits"]:
        parts += ["BENEFITS", _bullets(p["benefits"], rng), ""]
    if p["eeo"]:
        parts.append(p["eeo"])
    return "\n".join(x for x in parts if x is not None).strip()


def layout_prose(rng: random.Random, p: dict[str, Any]) -> str:
    """Flowing paragraphs -- no bullets, no headers. Harder to extract from."""
    who = p["company_txt"] or "A stealth-mode startup"
    s = [f"{who} is looking for a {p['title']}."]
    if p["loc_txt"]:
        s.append(f"The role is based in {p['loc_txt'].replace('Location: ', '')}.")
    if p["remote_txt"]:
        s.append(p["remote_txt"])
    if p["employment_txt"]:
        s.append(f"This is a {p['employment_txt'].lower().rstrip('.')} position.")
    s.append(p["about"] or "You will join a small team shipping quickly.")
    req = ", ".join(p["req_surface"][:-1]) + (f" and {p['req_surface'][-1]}" if len(p["req_surface"]) > 1 else p["req_surface"][0] if p["req_surface"] else "")
    if req:
        s.append(f"We are looking for someone with strong hands-on experience in {req}.")
    if p["years_txt"]:
        s.append(p["years_txt"].rstrip(".!") + ".")
    if p["nice_surface"]:
        s.append(f"Familiarity with {' or '.join(p['nice_surface'])} would be a plus, but is not required.")
    if p["salary_txt"]:
        s.append(f"The compensation for this role is {p['salary_txt'].split(':')[-1].strip()}.")
    if p["eeo"]:
        s.append(p["eeo"])
    return " ".join(s)


def layout_minimal(rng: random.Random, p: dict[str, Any]) -> str:
    """Terse job-board style. Often missing most fields."""
    head = p["title"]
    if p["company_txt"]:
        head += f" @ {p['company_txt']}"
    lines = [head]
    bits = [x for x in [p["loc_txt"], p["remote_txt"].rstrip("."), p["employment_txt"], p["salary_txt"]] if x]
    if bits:
        lines.append(" | ".join(bits))
    if p["req_surface"]:
        lines.append("Skills: " + ", ".join(p["req_surface"]))
    if p["years_txt"]:
        lines.append(p["years_txt"])
    return "\n".join(lines)


def layout_recruiter(rng: random.Random, p: dict[str, Any]) -> str:
    """Recruiter outreach message -- conversational, fields buried in prose."""
    who = p["company_txt"] or "one of my clients (a stealth startup)"
    s = [rng.choice(["Hi there,", "Hey!", "Hello,"]), ""]
    s.append(f"I came across your profile and wanted to reach out about a {p['title']} opening at {who}.")
    if p["loc_txt"] or p["remote_txt"]:
        s.append(" ".join(x for x in [p["loc_txt"], p["remote_txt"]] if x))
    if p["employment_txt"]:
        s.append(f"It's a {p['employment_txt'].lower().rstrip('.')} role.")
    if p["req_surface"]:
        s.append(f"They need someone strong in {', '.join(p['req_surface'])}.")
    if p["years_txt"]:
        s.append(f"Ideally {p['years_txt'].lower().rstrip('.!')}.")
    if p["salary_txt"]:
        s.append(f"Budget is {p['salary_txt'].split(':')[-1].strip()}.")
    s += ["", "Let me know if you'd like to chat.", "", rng.choice(["Best,", "Thanks,", "Cheers,"]), "Alex"]
    return "\n".join(s)


def layout_scrappy(rng: random.Random, p: dict[str, Any]) -> str:
    """ALL-CAPS shouty startup post with inconsistent punctuation."""
    lines = [f"*** {p['title'].upper()} - WE'RE HIRING ***"]
    if p["company_txt"]:
        lines.append(p["company_txt"].upper())
    bits = [x for x in [p["loc_txt"], p["remote_txt"].rstrip("."), p["employment_txt"]] if x]
    if bits:
        lines.append(" // ".join(b.upper() for b in bits))
    lines.append("")
    lines.append("WHAT YOU'LL DO:")
    lines += [f">> {r}" for r in p["responsibilities"]]
    lines.append("")
    lines.append("WHAT WE NEED:")
    reqs = list(p["req_lines"])
    if p["years_txt"]:
        reqs.insert(0, p["years_txt"])
    lines += [f">> {r}" for r in reqs]
    if p["salary_txt"]:
        lines += ["", f"$$$: {p['salary_txt']}"]
    lines += ["", "APPLY NOW - we move fast!!"]
    return "\n".join(lines)


def layout_table(rng: random.Random, p: dict[str, Any]) -> str:
    """Key: value header block followed by a short description."""
    rows = [("Position", p["title"])]
    if p["company_txt"]:
        rows.append(("Company", p["company_txt"]))
    if p["loc_txt"]:
        rows.append(("Location", p["loc_txt"].replace("Location: ", "")))
    if p["remote_txt"]:
        rows.append(("Work Setup", p["remote_txt"].rstrip(".")))
    if p["employment_txt"]:
        rows.append(("Type", p["employment_txt"]))
    if p["salary_txt"]:
        rows.append(("Compensation", p["salary_txt"].split(":")[-1].strip()))
    if p["years_txt"]:
        rows.append(("Experience", p["years_txt"]))
    width = max(len(k) for k, _ in rows)
    out = [f"{k.ljust(width)} : {v}" for k, v in rows]
    out += ["", "Required Skills:", _bullets(p["req_surface"], rng)]
    if p["nice_surface"]:
        out += ["", "Preferred (not required):", _bullets(p["nice_surface"], rng)]
    if p["about"]:
        out += ["", p["about"]]
    return "\n".join(out)


LAYOUTS: list[tuple[Callable[[random.Random, dict], str], float]] = [
    (layout_structured, 30),
    (layout_prose, 18),
    (layout_minimal, 14),
    (layout_recruiter, 12),
    (layout_scrappy, 10),
    (layout_table, 16),
]


# ---------------------------------------------------------------------------
# Sampling one example
# ---------------------------------------------------------------------------


def sample_example(rng: random.Random) -> tuple[str, dict[str, Any]]:
    role = rng.choice(ROLES)

    # --- title + implied seniority ------------------------------------------
    forced_skill: str | None = None
    if role["skill_titles"] and rng.random() < 0.12:
        title, forced_skill = rng.choice(list(role["skill_titles"].items()))
        yr_lo, yr_hi = 2, 6
        prefix = ""
    else:
        prefix, (yr_lo, yr_hi) = rng.choice(SENIORITY)
        base = rng.choice(role["titles"])
        # Some role titles already carry seniority ("Senior Product Manager",
        # "Product Design Lead"). Stacking a prefix on those yields "Principal
        # Senior Product Manager", and keeping the drawn year band yields
        # "Senior Product Manager / 0+ years". Adopt the title's own band.
        own = next((w for w in ("Senior", "Staff", "Principal", "Lead") if w in base), None)
        if own:
            prefix = ""
            yr_lo, yr_hi = dict(SENIORITY)[own + " "]
        title = prefix + base
    if rng.random() < 0.10:
        title += rng.choice([" (Remote)", " - Contract", " II", " III", ", Platform Team"])

    # Derived from the final title rather than the prefix, so it also catches
    # role titles that were already senior before any prefix was applied.
    is_senior = any(w in title for w in ("Senior", "Staff", "Principal", "Lead"))

    # --- experience ---------------------------------------------------------
    yr_lo = max(0, yr_lo + rng.choice([-1, 0, 0, 1]))
    yr_hi = max(yr_lo + 2, yr_hi)
    years_txt, years_patch = render_years(rng, yr_lo, yr_hi, allow_entry=not is_senior)

    # --- company ------------------------------------------------------------
    if rng.random() < 0.10:
        company, company_txt = None, ""
    else:
        company = rng.choice(COMPANIES)
        company_txt = company

    # --- location + remote --------------------------------------------------
    remote_type = rng.choices(["remote", "hybrid", "onsite", None], weights=[30, 22, 30, 18])[0]
    if remote_type == "remote" and rng.random() < 0.55:
        location, loc_txt = None, ""  # fully remote, no anchor city
    elif rng.random() < 0.08:
        location, loc_txt = None, ""  # location simply omitted
    else:
        location = rng.choice(LOCATIONS)
        loc_txt = rng.choice([location, f"Location: {location}", f"{location} (HQ)"])
    remote_txt = render_remote(rng, remote_type, location)

    # --- employment type ----------------------------------------------------
    # Senior titles never get the internship draw -- "Principal Engineer,
    # Internship, no prior experience required" is not a posting that exists.
    employment_type = rng.choices(
        ["full_time", "part_time", "contract", "internship", "temporary", None],
        weights=[46, 7, 16, 0 if is_senior else 7, 5, 19],
    )[0]
    if employment_type == "internship":
        years_txt, years_patch = rng.choice([("", {"years_experience": None}),
                                             ("No prior experience required.", {"years_experience": 0})])
    employment_txt = render_employment(rng, employment_type)

    # --- skills -------------------------------------------------------------
    pool = list(role["skills"])
    rng.shuffle(pool)
    n_req = rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[4, 10, 18, 22, 20, 14, 12])[0]
    n_req = min(n_req, len(pool))
    required = pool[:n_req]
    if forced_skill:
        # A skill named in the title is its own first mention, so it sorts first.
        required = [forced_skill] + [s for s in required if s != forced_skill]
    remaining = [s for s in pool[n_req:] if s != forced_skill]
    n_nice = rng.choices([0, 1, 2, 3], weights=[42, 26, 20, 12])[0]
    nice = remaining[:min(n_nice, len(remaining))]

    req_surface = [skill_surface(rng, s) for s in required]
    nice_surface = [skill_surface(rng, s) for s in nice]

    req_lines = [
        rng.choice([
            f"Strong experience with {s}",
            f"Proficiency in {s}",
            f"Hands-on {s} experience",
            f"Deep knowledge of {s}",
            f"Production experience with {s}",
            f"{s}",
        ])
        for s in req_surface
    ]
    if rng.random() < 0.5:
        req_lines.append(rng.choice(SOFT_SKILLS).capitalize())  # distractor: not a hard skill
    nice_lines = [rng.choice([f"Exposure to {s}", f"{s} a plus", f"Familiarity with {s}"]) for s in nice_surface]

    # --- salary -------------------------------------------------------------
    band_lo, band_hi = role["band"]
    seniority_shift = {"Junior ": -0.20, "": 0.0, "Senior ": 0.15, "Staff ": 0.28,
                       "Principal ": 0.40, "Lead ": 0.20}.get(prefix, 0.0)
    lo = int(round(band_lo * (1 + seniority_shift) / 5000) * 5000)
    hi = int(round(band_hi * (1 + seniority_shift) / 5000) * 5000)
    if employment_type == "internship":
        lo, hi = 60000, 85000
    lo = max(30000, lo)
    hi = max(lo + 10000, hi)
    salary_txt, salary_patch = render_salary(rng, lo, hi)

    # --- filler -------------------------------------------------------------
    about = ""
    if rng.random() < 0.7:
        about = rng.choice([
            f"We are a fast-growing {rng.choice(INDUSTRY)} company backed by top-tier investors.",
            f"Our team is rebuilding {rng.choice(INDUSTRY)} infrastructure from the ground up.",
            f"Join a {rng.randint(12, 400)}-person team serving customers in {rng.randint(3, 60)} countries.",
        ])
    responsibilities = rng.sample([
        "Design, build and ship features end to end",
        "Partner with product and design on scoping",
        "Own services in production, including on-call",
        "Write clear technical documentation",
        "Review code and raise the bar for quality",
        "Mentor teammates and grow the team's capabilities",
        "Improve observability, latency and reliability",
        "Work directly with customers to understand needs",
    ], k=rng.randint(2, 4))
    benefits = rng.sample(BENEFITS, k=rng.randint(0, 4))
    eeo = rng.choice(EEO).format(company=company or "The company") if rng.random() < 0.35 else ""

    # --- assemble label -----------------------------------------------------
    label: dict[str, Any] = {
        "title": title,
        "company": company,
        "location": location,
        "salary_min": None,
        "salary_max": None,
        "remote_type": remote_type,
        "employment_type": employment_type,
        "required_skills": required,
        "years_experience": None,
    }
    label.update(salary_patch)
    label.update(years_patch)

    parts = {
        "title": title, "company_txt": company_txt, "loc_txt": loc_txt,
        "remote_txt": remote_txt, "employment_txt": employment_txt,
        "salary_txt": salary_txt, "years_txt": years_txt,
        "req_surface": req_surface, "nice_surface": nice_surface,
        "req_lines": req_lines, "nice_lines": nice_lines,
        "responsibilities": responsibilities, "benefits": benefits,
        "about": about, "eeo": eeo,
    }

    layout = rng.choices([l for l, _ in LAYOUTS], weights=[w for _, w in LAYOUTS])[0]
    text = layout(rng, parts)

    # Light surface noise: real postings have stray whitespace and typos.
    if rng.random() < 0.15:
        text = text.replace(" and ", " adn ", 1)
    if rng.random() < 0.12:
        text = text.replace("\n", "\n\n", 1)

    return text.strip(), canonicalize(label)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic job-posting extraction data.")
    ap.add_argument("--n", type=int, default=1500, help="number of unique examples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--splits", default="0.8,0.1,0.1", help="train,val,test fractions")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = args.n * 60

    while len(rows) < args.n and attempts < max_attempts:
        attempts += 1
        text, label = sample_example(rng)
        # Dedupe on the posting text. Duplicates that straddle the split
        # boundary are train/test leakage and would inflate test accuracy.
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        ok, err = validate(label)
        if not ok:  # a generator bug must never become a silent bad label
            raise SystemExit(f"generated an invalid label: {err}\n{label}")
        seen.add(digest)
        rows.append({"id": len(rows), "posting": text, "label": label})

    if len(rows) < args.n:
        print(f"warning: only produced {len(rows)}/{args.n} unique examples", file=sys.stderr)

    # Split AFTER dedupe so no posting text appears in two splits.
    rng.shuffle(rows)
    f_train, f_val, f_test = (float(x) for x in args.splits.split(","))
    n = len(rows)
    n_train, n_val = int(n * f_train), int(n * f_val)
    splits = {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "test": rows[n_train + n_val :],
    }

    os.makedirs(args.out, exist_ok=True)
    for name, items in splits.items():
        path = os.path.join(args.out, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in items:
                f.write(json.dumps({"id": r["id"], "posting": r["posting"],
                                    "label": r["label"]}, ensure_ascii=False) + "\n")
        print(f"wrote {len(items):5d} -> {path}")

    # Coverage report: silent class imbalance is the most common reason a
    # fine-tune looks fine in aggregate and fails on a whole category.
    print("\nfield coverage (fraction non-null, all splits):")
    for key in FIELD_ORDER:
        if key == "required_skills":
            avg = sum(len(r["label"][key]) for r in rows) / n
            print(f"  {key:18s} avg items = {avg:.2f}")
        else:
            nn = sum(1 for r in rows if r["label"][key] is not None)
            print(f"  {key:18s} non-null  = {nn / n:.1%}")
    for key in ("remote_type", "employment_type"):
        counts: dict[Any, int] = {}
        for r in rows:
            counts[r["label"][key]] = counts.get(r["label"][key], 0) + 1
        pretty = ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda x: str(x[0])))
        print(f"  {key:18s} {pretty}")
    lens = sorted(len(r["posting"]) for r in rows)
    print(f"\nposting length chars: min={lens[0]} p50={lens[n // 2]} p95={lens[int(n * 0.95)]} max={lens[-1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
