"""
Step 1: download the datasets, label, clean, and split by domain.

    python prepare_data.py                    # full data
    python prepare_data.py --sample-frac 0.05 # quick dry run on 5%
    python prepare_data.py --tranco-date 2026-11-28   # rebuild an earlier split exactly

The Tranco ranking changes every day, and it decides part of the legit rows, the allowlist
and therefore which domain lands in which split. Without --tranco-date the latest list is
used; data/tranco_list.json records which one, so a split can be rebuilt later.

Writes data/splits.pkl, which every train_*.py script reads, so all models are
trained and tested on exactly the same rows. Also writes data/allowlist.txt
(well-known domains the app treats as legit).

Synthetic legit login/account pages on well-known domains are added to the
TRAIN split only. Val, test and external stay 100% real data.

Labels everywhere: 1 = phishing, 0 = legit.
"""
import argparse
import json
import os
import random
import string
import urllib.request
import zipfile

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import ALLOWLIST_FILE, DATA_DIR, SANITY, SEED, SPLITS_FILE
from url_features import is_shared_platform, normalize_url, registered_domain

PHIUSIIL_ZIP_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
KAGGLE_SITE_URLS = "taruntiwarihp/phishing-site-urls"       # training
KAGGLE_MALICIOUS = "sid321axn/malicious-urls-dataset"       # external test only


def download_and_unzip(url, zip_name, member):
    folder = DATA_DIR / zip_name.split(".")[0]
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / member
    if not out.exists():
        zip_path = folder / zip_name
        if not zip_path.exists():
            print("downloading", url)
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extract(member, folder)
    return out


def kaggle_csv(dataset, filename):
    # Public datasets usually download without a login. If kagglehub asks for
    # credentials, put kaggle.json in ~/.kaggle/ (Kaggle → Settings → API).
    import kagglehub
    return os.path.join(kagglehub.dataset_download(dataset), filename)


TRANCO_DATE = None          # set from --tranco-date in main()
TRANCO_API = "https://tranco-list.eu/api/lists/date/{date}"


def tranco_path():
    """The Tranco top-1M CSV: the latest list, or the archived daily list of TRANCO_DATE."""
    if not TRANCO_DATE:
        path = download_and_unzip(TRANCO_ZIP_URL, "tranco.zip", "top-1m.csv")
        info = {"list": "latest", "url": TRANCO_ZIP_URL}
    else:
        folder = DATA_DIR / f"tranco_{TRANCO_DATE}"
        path = folder / "top-1m.csv"
        meta = folder / "list.json"
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(TRANCO_API.format(date=TRANCO_DATE), timeout=30) as r:
                found = json.load(r)
            if not found.get("available"):
                raise SystemExit(f"Tranco has no list for {TRANCO_DATE}: {found}")
            print(f"downloading Tranco list {found['list_id']} ({TRANCO_DATE})")
            urllib.request.urlretrieve(found["download"], path)
            meta.write_text(json.dumps({"date": TRANCO_DATE, "list_id": found["list_id"],
                                        "url": found["download"]}))
        info = {"list": "archived", **json.loads(meta.read_text())}
    (DATA_DIR / "tranco_list.json").write_text(json.dumps(info))
    return path


def load_tranco(n):
    return pd.read_csv(tranco_path(), header=None, names=["rank", "domain"], nrows=n)["domain"].astype(str).str.lower()


def build_allowlist(n):
    """Top-n Tranco registered domains, minus shared platforms anyone can publish on."""
    domains = {registered_domain(d) for d in load_tranco(n)}
    return sorted(d for d in domains if d and not is_shared_platform(d))


# ---------------------------------------------------------------------------
# Synthetic legit pages. The real datasets have almost no legit login/account
# pages (PhiUSIIL legit = bare homepages, Kaggle legit = mostly articles), so the
# models learned "login/signin => phishing". These teach them that a login page
# on a real domain is fine; what matters is WHICH domain it's on.
AUTH_PATHS = """
    login signin sign-in log-in logon auth/login account/login accounts/login user/login
    users/sign_in session/new signup register join account my-account myaccount
    account/settings account/security settings/security profile password/reset
    forgot-password account/recovery verify-email checkout cart billing payments wallet
    orders dashboard oauth/authorize sso 2fa logout signin/v2/identifier ap/signin
""".split()
AUTH_QUERIES = ["", "", "", "?next=%2f{w}", "?continue=https%3a%2f%2f{host}%2f{w}",
                "?returnurl=%2f{w}", "?redirect_uri=https%3a%2f%2f{host}%2fcallback&client_id={hex}",
                "?lang={lang}", "?service={w}"]
OTHER_PATHS = ["{w}", "{w}/{w}", "{w}/{w}-{w}", "{w}/{num}", "{w}?id={num}", "search?q={w}+{w}",
               "watch?v={id}", "p/{id}", "{lang}/{w}", "{lang}/{w}/{w}", "{w}/{w}.html", "{w}.php",
               "index.php?page={w}", "{year}/{mm}/{w}-{w}-{w}", "{w}?ref={w}&utm_source={w}",
               "questions/{num}/{w}-{w}", "in/{w}-{w}", "wiki/{W}", "{w}/{id}/{w}"]
SUBDOMAINS = ["", "", "", "", "accounts.", "login.", "auth.", "secure.", "my.", "account.",
              "signin.", "id.", "m.", "help.", "support.", "app.", "en.", "mail.", "pay."]
WORDS = """
    home news product products pricing team careers blog guide report update security privacy
    help center order orders store music video photos games travel sports weather finance
    health docs api developer community events support download app mobile settings search
    deals shop library learn courses about contact terms policy jobs legal status
""".split()
LANGS = ["en", "en-us", "en-gb", "de", "fr", "es", "hi", "ja", "pt-br"]


def make_legit_pages(domains, n, rng):
    def fill(template, host):
        out = template
        while "{" in out:
            out = (out.replace("{w}", rng.choice(WORDS), 1).replace("{W}", rng.choice(WORDS).title(), 1)
                      .replace("{num}", str(rng.randint(1, 9_999_999)), 1)
                      .replace("{id}", "".join(rng.choices(string.ascii_letters + string.digits + "-_", k=11)), 1)
                      .replace("{hex}", "".join(rng.choices("0123456789abcdef", k=rng.choice([16, 24, 32]))), 1)
                      .replace("{lang}", rng.choice(LANGS), 1).replace("{host}", host, 1)
                      .replace("{year}", str(rng.randint(2015, 2026)), 1)
                      .replace("{mm}", f"{rng.randint(1, 12):02d}", 1))
        return out

    urls = []
    for _ in range(n):
        domain = rng.choice(domains)
        host = rng.choice(SUBDOMAINS) + domain
        if rng.random() < 0.6:
            path = rng.choice(AUTH_PATHS) + fill(rng.choice(AUTH_QUERIES), host)
        else:
            path = fill(rng.choice(OTHER_PATHS), host)
        urls.append(normalize_url(f"{host}/{path}"))
    return urls


def augment_train(splits, allowlist, n):
    held_out = set(splits["val"].group) | set(splits["test"].group)
    sanity_domains = {registered_domain(u) for u, _ in SANITY}
    domains = [d for d in allowlist if d not in held_out and d not in sanity_domains]
    urls = make_legit_pages(domains, n, random.Random(SEED))
    aug = pd.DataFrame({"url": urls, "y": 0, "source": "synthetic_legit"}).drop_duplicates("url")
    aug = aug[~aug["url"].isin(set(splits["train"].url))]
    aug["group"] = aug["url"].map(registered_domain)
    print(f"\nadded {len(aug):,} synthetic legit pages on {aug.group.nunique():,} well-known domains (train only)")
    print(aug["url"].sample(8, random_state=SEED).to_string(index=False))
    return pd.concat([splits["train"], aug], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_sources(n_tranco):
    phi =pd.read_csv(download_and_unzip(PHIUSIIL_ZIP_URL, "phiusiil.zip", "PhiUSIIL_Phishing_URL_Dataset.csv"),
                      usecols=["URL", "label"], encoding_errors="replace")
    # PhiUSIIL uses label 1 = LEGITIMATE, so flip it.
    phi = pd.DataFrame({"url": phi["URL"], "y": 1 - phi["label"], "source": "phiusiil"})

    site = pd.read_csv(kaggle_csv(KAGGLE_SITE_URLS, "phishing_site_urls.csv"))
    site = pd.DataFrame({"url": site["URL"], "y": (site["Label"] == "bad").astype(int), "source": "site_urls"})

    tranco = pd.DataFrame({"url": load_tranco(n_tranco), "y": 0, "source": "tranco"})

    mal = pd.read_csv(kaggle_csv(KAGGLE_MALICIOUS, "malicious_phish.csv"))
    mal = mal[mal["type"].isin(["benign", "phishing"])]
    external = pd.DataFrame({"url": mal["url"], "y": (mal["type"] == "phishing").astype(int),
                             "source": "malicious_urls"})
    return pd.concat([phi, site, tranco], ignore_index=True), external


def quirk_table(df, col):
    s = df[col].astype(str)
    return pd.DataFrame({
        "starts_with_scheme": s.str.match(r"^[a-zA-Z]+://"),
        "starts_with_www": s.str.match(r"^([a-zA-Z]+://)?www\."),
        "has_path": s.str.replace(r"^[a-zA-Z]+://", "", regex=True).str.contains(r"/."),
    }).groupby([df["source"], df["y"]]).mean().round(3)


def clean(raw, external):
    raw = raw.dropna(subset=["url"]).copy()
    raw["norm"] = raw["url"].map(normalize_url)

    # Why normalizing matters: in raw PhiUSIIL every legit URL starts with
    # 'https://www.' and none has a path, an easy shortcut for a model to cheat with.
    print("\nShare of rows BEFORE normalizing:\n", quirk_table(raw, "url"))
    print("\nShare of rows AFTER normalizing:\n", quirk_table(raw, "norm"))

    df = raw[raw["norm"].str.len() > 3]
    n_labels = df.groupby("norm")["y"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)          # same URL, both labels -> drop
    df = df[~df["norm"].isin(conflicting)].drop_duplicates("norm")
    df = df[["norm", "y", "source"]].rename(columns={"norm": "url"}).reset_index(drop=True)

    external = external.dropna(subset=["url"]).copy()
    external["url"] = external["url"].map(normalize_url)
    external = external[external["url"].str.len() > 3].drop_duplicates("url")
    external = external[~external["url"].isin(set(df["url"]))].reset_index(drop=True)

    print(f"\nconflicting labels dropped: {len(conflicting):,}")
    return df, external


def split_by_domain(df):
    """~70% train / 10% val / 20% test; every registered domain lands in one set only."""
    df = df.copy()
    df["group"] = df["url"].map(registered_domain)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trval_idx, test_idx = next(gss.split(df, groups=df["group"]))
    trval, test = df.iloc[trval_idx], df.iloc[test_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)  # 0.125 * 0.8 = 10%
    tr_idx, val_idx = next(gss.split(trval, groups=trval["group"]))
    train, val = trval.iloc[tr_idx], trval.iloc[val_idx]
    assert not (set(train.group) & set(test.group)) and not (set(train.group) & set(val.group))
    return {k: v.reset_index(drop=True) for k, v in [("train", train), ("val", val), ("test", test)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample-frac", type=float, default=None, help="use only this fraction of the data")
    ap.add_argument("--n-tranco", type=int, default=20_000, help="top Tranco domains to add as legit")
    ap.add_argument("--n-allowlist", type=int, default=10_000, help="top Tranco domains for the allowlist")
    ap.add_argument("--n-synthetic", type=int, default=40_000,
                    help="synthetic legit login/account pages to add to train (0 = none)")
    ap.add_argument("--tranco-date", default=None, metavar="YYYY-MM-DD",
                    help="use Tranco's archived list of this day instead of the latest one")
    args = ap.parse_args()
    global TRANCO_DATE
    TRANCO_DATE = args.tranco_date

    raw, external = load_sources(args.n_tranco)
    if args.sample_frac:
        raw = raw.sample(frac=args.sample_frac, random_state=SEED)
        external = external.sample(frac=args.sample_frac, random_state=SEED)

    print(raw.groupby(["source", "y"]).size().unstack(fill_value=0).rename(columns={0: "legit", 1: "phishing"}))
    for label, name in [(0, "LEGIT"), (1, "PHISHING")]:
        print(f"\nPhiUSIIL samples now labelled {name} (check these look right):")
        print(raw[(raw.source == "phiusiil") & (raw.y == label)]["url"].head(4).to_string(index=False))

    df, external = clean(raw, external)
    splits = split_by_domain(df)
    allowlist = build_allowlist(args.n_allowlist)
    n_synthetic = int(args.n_synthetic * (args.sample_frac or 1))
    if n_synthetic:
        splits["train"] = augment_train(splits, allowlist, n_synthetic)
    splits["external"] = external

    print()
    for name, part in splits.items():
        print(f"{name:9s} {len(part):9,} rows  {part.y.mean():6.1%} phishing")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(splits, SPLITS_FILE)
    ALLOWLIST_FILE.write_text("\n".join(allowlist) + "\n")
    print(f"\nsaved {SPLITS_FILE}\nsaved {ALLOWLIST_FILE} ({len(allowlist):,} domains)")


if __name__ == "__main__":
    main()
