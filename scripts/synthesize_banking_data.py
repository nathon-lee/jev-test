"""Synthesize a privacy-safe banking dataset from a seed CSV.

Learns per-column empirical distributions (categorical frequencies, numeric
values with jitter, date ranges) from the seed file, and regenerates all PII
fields (names, phone, email, address) from scratch so no real record survives.

Usage:
    python scripts/synthesize_banking_data.py --seed-csv <seed.csv> \
        --out <out.csv> [--rows N] [--random-seed 42]
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta

PII_COLUMNS = {
    "First Name", "Last Name", "Address", "Contact Number", "Email",
}

DATE_COLUMNS = {
    "Date Of Account Opening", "Last Transaction Date", "Transaction Date",
    "Approval/Rejection Date", "Payment Due Date",
    "Last Credit Card Payment Date", "Feedback Date", "Resolution Date",
}

ID_COLUMNS = {"Customer ID", "TransactionID", "Loan ID", "CardID", "Feedback ID"}

INT_COLUMNS = {"Age", "Branch ID", "Loan Term", "Rewards Points", "Anomaly"}

CATEGORICAL_COLUMNS = {
    "Gender", "City", "Account Type", "Transaction Type", "Loan Type",
    "Loan Status", "Card Type", "Feedback Type", "Resolution Status",
}

MONEY_COLUMNS = {
    "Account Balance", "Transaction Amount", "Account Balance After Transaction",
    "Loan Amount", "Interest Rate", "Credit Limit", "Credit Card Balance",
    "Minimum Payment Due",
}

FIRST_NAMES = [
    "Aaron", "Abigail", "Adam", "Adrian", "Alan", "Alice", "Amanda", "Amber",
    "Amy", "Andrea", "Angela", "Anna", "Anthony", "Ashley", "Austin",
    "Barbara", "Benjamin", "Beth", "Brandon", "Brenda", "Brian", "Brittany",
    "Caleb", "Cameron", "Carl", "Carol", "Carolyn", "Catherine", "Charles",
    "Cheryl", "Christian", "Christina", "Christopher", "Cindy", "Claire",
    "Cole", "Colin", "Connor", "Craig", "Crystal", "Cynthia", "Dale",
    "Daniel", "Danielle", "David", "Dawn", "Deborah", "Denise", "Dennis",
    "Derek", "Diana", "Diane", "Donald", "Donna", "Dorothy", "Douglas",
    "Dylan", "Edward", "Elaine", "Eleanor", "Elizabeth", "Emily", "Emma",
    "Eric", "Erica", "Ethan", "Eugene", "Evan", "Evelyn", "Felicia",
    "Frances", "Frank", "Gabriel", "Gary", "George", "Gerald", "Gina",
    "Glenn", "Grace", "Gregory", "Hannah", "Harold", "Heather", "Helen",
    "Henry", "Holly", "Howard", "Ian", "Irene", "Isaac", "Isabella", "Jack",
    "Jacob", "Jacqueline", "James", "Jamie", "Jane", "Janet", "Janice",
    "Jared", "Jason", "Jean", "Jeffrey", "Jennifer", "Jeremy", "Jesse",
    "Jessica", "Jill", "Joan", "Joanna", "Jocelyn", "Joel", "John", "Jonathan",
    "Jordan", "Jose", "Joseph", "Joshua", "Joyce", "Juan", "Judith", "Julia",
    "Julie", "Justin", "Karen", "Katherine", "Kathleen", "Kathryn", "Keith",
    "Kelly", "Kenneth", "Kevin", "Kimberly", "Kyle", "Larry", "Laura",
    "Lauren", "Lawrence", "Leah", "Leonard", "Leslie", "Lillian", "Linda",
    "Lisa", "Logan", "Lori", "Louis", "Lucas", "Luke", "Madison", "Marcus",
    "Margaret", "Maria", "Marie", "Marilyn", "Mark", "Martha", "Martin",
    "Mary", "Mason", "Matthew", "Megan", "Melissa", "Michael", "Michelle",
    "Miranda", "Monica", "Nancy", "Natalie", "Nathan", "Nicholas", "Nicole",
    "Noah", "Nora", "Norman", "Olivia", "Oscar", "Pamela", "Patricia",
    "Patrick", "Paul", "Paula", "Peter", "Philip", "Phillip", "Rachel",
    "Ralph", "Randy", "Raymond", "Rebecca", "Regina", "Richard", "Robert",
    "Roger", "Ronald", "Rose", "Russell", "Ruth", "Ryan", "Samantha",
    "Samuel", "Sandra", "Sara", "Sarah", "Scott", "Sean", "Sharon", "Shawn",
    "Shirley", "Sophia", "Stephanie", "Stephen", "Steven", "Susan", "Tammy",
    "Teresa", "Terry", "Theodore", "Theresa", "Thomas", "Tiffany", "Timothy",
    "Tina", "Todd", "Tracy", "Travis", "Tyler", "Valerie", "Vanessa",
    "Victor", "Victoria", "Vincent", "Virginia", "Walter", "Wayne", "Wendy",
    "William", "Zachary", "Zoe",
]

LAST_NAMES = [
    "Adams", "Alexander", "Allen", "Anderson", "Bailey", "Baker", "Barnes",
    "Bell", "Bennett", "Brooks", "Brown", "Bryant", "Butler", "Campbell",
    "Carter", "Castillo", "Chavez", "Clark", "Coleman", "Collins", "Cook",
    "Cooper", "Cox", "Cruz", "Davis", "Diaz", "Edwards", "Evans", "Fisher",
    "Flores", "Ford", "Foster", "Garcia", "Gibson", "Gomez", "Gonzalez",
    "Gordon", "Graham", "Grant", "Gray", "Green", "Griffin", "Gutierrez",
    "Hall", "Hamilton", "Harris", "Harrison", "Hayes", "Henderson",
    "Hernandez", "Herrera", "Hill", "Holmes", "Howard", "Hughes", "Hunter",
    "Jackson", "James", "Jenkins", "Jimenez", "Johnson", "Jones", "Jordan",
    "Kelly", "Kennedy", "Kim", "King", "Knight", "Lee", "Lewis", "Long",
    "Lopez", "Marshall", "Martin", "Martinez", "Mason", "McDonald", "Medina",
    "Mendoza", "Meyer", "Miller", "Mitchell", "Moore", "Morales", "Morgan",
    "Morris", "Murphy", "Murray", "Myers", "Nelson", "Nguyen", "Ortiz",
    "Owens", "Palmer", "Parker", "Patel", "Patterson", "Perez", "Perry",
    "Peterson", "Phillips", "Porter", "Powell", "Price", "Ramirez", "Ramos",
    "Reed", "Reyes", "Reynolds", "Richardson", "Rivera", "Roberts",
    "Robinson", "Rodriguez", "Rogers", "Romero", "Ross", "Ruiz", "Russell",
    "Salazar", "Sanchez", "Sanders", "Scott", "Shaw", "Simmons", "Smith",
    "Snyder", "Spencer", "Stevens", "Stewart", "Stone", "Sullivan", "Taylor",
    "Thomas", "Thompson", "Torres", "Tucker", "Turner", "Vargas", "Vasquez",
    "Wagner", "Walker", "Wallace", "Ward", "Warren", "Washington", "Watson",
    "Weaver", "Webb", "Wells", "West", "White", "Williams", "Wilson", "Wood",
    "Wright", "Young",
]

STREET_NAMES = [
    "Maple", "Oak", "Cedar", "Pine", "Elm", "Willow", "Birch", "Walnut",
    "Chestnut", "Sycamore", "Magnolia", "Juniper", "Aspen", "Laurel",
    "Hickory", "Spruce", "Poplar", "Dogwood", "Hawthorn", "Cottonwood",
]

STREET_TYPES = ["St", "Ave", "Blvd", "Dr", "Ln", "Rd", "Ct", "Way"]

EMAIL_DOMAINS = ["kag.com", "mailbay.net", "postbox.org", "inboxly.com"]

DATE_FORMAT_HINT = "m/d/yyyy"


def parse_date(value: str) -> date | None:
    try:
        month, day, year = value.strip().split("/")
        return date(int(year), int(month), int(day))
    except (ValueError, AttributeError):
        return None


def format_date(d: date) -> str:
    return f"{d.month}/{d.day}/{d.year}"


def decimals_of(value: str) -> int:
    return len(value.split(".")[1]) if "." in value else 0


def fmt_money(value: float) -> str:
    """Format with up to 2 decimals, trimming trailing zeros (seed style)."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


class ColumnProfile:
    """Empirical profile of one seed column."""

    def __init__(self, name: str, values: list[str]):
        self.name = name
        self.values = values
        self.date_range: tuple[date, date] | None = None
        self.float_values: list[float] | None = None
        self.max_decimals = 0

        if name in DATE_COLUMNS:
            parsed = [d for d in (parse_date(v) for v in values) if d]
            if parsed:
                self.date_range = (min(parsed), max(parsed))
        elif name in MONEY_COLUMNS:
            floats = []
            for v in values:
                try:
                    floats.append(float(v))
                    self.max_decimals = max(self.max_decimals, decimals_of(v))
                except ValueError:
                    pass
            self.float_values = floats

    def sample_date(self, rng: random.Random) -> str:
        lo, hi = self.date_range
        offset = rng.randint(0, (hi - lo).days)
        return format_date(lo + timedelta(days=offset))

    def sample_number(self, rng: random.Random) -> float:
        # Empirical resampling with jitter preserves the seed's marginal
        # distribution without copying exact values.
        base = rng.choice(self.float_values)
        lo, hi = min(self.float_values), max(self.float_values)
        jitter = rng.gauss(0, (hi - lo) * 0.01) if hi > lo else 0.0
        return round(min(max(base + jitter, lo), hi), max(self.max_decimals, 2))

    def sample_categorical(self, rng: random.Random) -> str:
        return rng.choice(self.values)


def load_seed(path: str) -> tuple[list[str], dict[str, ColumnProfile]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        columns: dict[str, list[str]] = {h: [] for h in header}
        for row in reader:
            for h in header:
                columns[h].append((row.get(h) or "").strip())
    return header, {h: ColumnProfile(h, vals) for h, vals in columns.items()}


def synthesize_row(
    idx: int,
    header: list[str],
    profiles: dict[str, ColumnProfile],
    rng: random.Random,
    used_emails: set[str],
) -> dict[str, str]:
    row: dict[str, str] = {}

    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    email_local = f"{first.lower()}.{last.lower()}"
    email = f"{email_local}@{rng.choice(EMAIL_DOMAINS)}"
    if email in used_emails:
        email = f"{email_local}{idx}@{rng.choice(EMAIL_DOMAINS)}"
    used_emails.add(email)

    pii = {
        "First Name": first,
        "Last Name": last,
        "Address": f"{rng.randint(10, 9999)} {rng.choice(STREET_NAMES)} {rng.choice(STREET_TYPES)}",
        "Contact Number": f"1{rng.randint(2000000000, 9999999999)}",
        "Email": email,
    }

    for col in header:
        profile = profiles[col]
        if col in ID_COLUMNS:
            row[col] = str(idx)
        elif col in PII_COLUMNS:
            row[col] = pii[col]
        elif col in DATE_COLUMNS and profile.date_range:
            row[col] = profile.sample_date(rng)
        elif col in MONEY_COLUMNS and profile.float_values:
            row[col] = fmt_money(profile.sample_number(rng))
        else:
            # Categorical and integer columns: empirical frequency sampling.
            row[col] = profile.sample_categorical(rng)

    # --- cross-column consistency fixes -----------------------------------
    # Last transaction can't precede account opening.
    opening = parse_date(row.get("Date Of Account Opening", ""))
    last_txn = parse_date(row.get("Last Transaction Date", ""))
    if opening and last_txn and last_txn < opening:
        hi = profiles["Last Transaction Date"].date_range[1]
        span = max((hi - opening).days, 0)
        row["Last Transaction Date"] = format_date(
            opening + timedelta(days=rng.randint(0, span))
        )

    # Balance after transaction follows from balance and transaction type.
    try:
        balance = float(row["Account Balance"])
        amount = float(row["Transaction Amount"])
        if row.get("Transaction Type") == "Deposit":
            after = balance + amount
        else:
            if amount > balance:
                amount = round(rng.uniform(0.01, balance), 2) if balance > 0 else 0.0
                row["Transaction Amount"] = fmt_money(amount)
            after = balance - amount
        row["Account Balance After Transaction"] = fmt_money(round(after, 2))
    except (KeyError, ValueError):
        pass

    # Minimum payment due is 5% of the credit card balance (as in the seed).
    try:
        cc_balance = float(row["Credit Card Balance"])
        row["Minimum Payment Due"] = fmt_money(round(cc_balance * 0.05, 2))
    except (KeyError, ValueError):
        pass

    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-csv", required=True, help="Path to the seed CSV")
    parser.add_argument("--out", required=True, help="Path for the synthetic CSV")
    parser.add_argument("--rows", type=int, default=None,
                        help="Number of rows to generate (default: same as seed)")
    parser.add_argument("--random-seed", type=int, default=42)
    args = parser.parse_args()

    header, profiles = load_seed(args.seed_csv)
    seed_rows = len(next(iter(profiles.values())).values) if profiles else 0
    n_rows = args.rows or seed_rows
    rng = random.Random(args.random_seed)
    # Block seed emails so no synthetic identity collides with a real record.
    used_emails: set[str] = set(profiles.get("Email").values) if "Email" in profiles else set()

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for i in range(1, n_rows + 1):
            writer.writerow(synthesize_row(i, header, profiles, rng, used_emails))

    print(f"Seed rows: {seed_rows}; synthesized {n_rows} rows -> {args.out}")


if __name__ == "__main__":
    main()
