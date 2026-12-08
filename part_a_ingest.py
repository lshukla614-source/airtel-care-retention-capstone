import json
import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    all_rows = []
    page = 1
    api_calls = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0

    while True:
        consecutive_failures = 0
        backoff = 1

        while True:
            api_calls += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout as exc:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive timeouts"
                    ) from exc
                sleep(backoff)
                simulated_wait_seconds += backoff
                backoff *= 2
                continue

            if resp.status_code in (400, 401):
                raise RuntimeError(f"API request failed with status {resp.status_code}")

            if resp.status_code == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive rate limits"
                    )
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else backoff
                sleep(wait)
                simulated_wait_seconds += wait
                if retry_after is None:
                    backoff *= 2
                continue

            data = resp.json()
            break

        if not data:
            break

        pages_with_data += 1
        all_rows.extend(data)
        page += 1

    seen = set()
    unique_rows = []
    for row in all_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats = {
        "raw_rows_fetched": len(all_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(all_rows) - len(unique_rows),
        "api_calls": api_calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": simulated_wait_seconds,
    }
    return unique_rows, stats


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    unauth_api = MockTicketAPI()
    unauth_resp = unauth_api.get(page=1, per_page=50, headers=None)
    stats["auth_failure_status"] = unauth_resp.status_code
    stats["auth_failure_retried"] = False

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print("Saved outputs/ingest_report.json:", stats)


if __name__ == "__main__":
    main()