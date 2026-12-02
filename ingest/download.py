from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "source_manifest.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LOG_PATH = PROJECT_ROOT / "data" / "processed" / "download_log.csv"


def choose_suffix(response: requests.Response) -> str:
    """Choose a file extension based on the response."""
    content_type = response.headers.get("content-type", "").lower()
    final_url = response.url.lower()

    if (
        "xml" in content_type
        or final_url.endswith(".xml")
        or ".xml?" in final_url
    ):
        return ".xml"

    if (
        "pdf" in content_type
        or final_url.endswith(".pdf")
        or ".pdf?" in final_url
    ):
        return ".pdf"

    return ".html"


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []

    with requests.Session() as session:
        session.headers.update(
            {
                "User-Agent": (
                    "F1-OPT-Rules-Assistant/0.1 "
                    "(educational portfolio project)"
                )
            }
        )

        for record in manifest.to_dict(orient="records"):
            doc_id = record["doc_id"]

            download_url = record.get("download_url", "")

            if not isinstance(download_url, str) or not download_url.strip():
                download_url = record["source_url"]

            try:
                response = session.get(
                    download_url,
                    timeout=30,
                    allow_redirects=True,
                )
                response.raise_for_status()

                suffix = choose_suffix(response)
                output_path = RAW_DIR / f"{doc_id}{suffix}"
                output_path.write_bytes(response.content)

                record.update(
                    {
                        "download_url_used": download_url,
                        "http_status": response.status_code,
                        "final_url": response.url,
                        "content_type": response.headers.get(
                            "content-type", ""
                        ),
                        "raw_path": str(
                            output_path.relative_to(PROJECT_ROOT)
                        ),
                        "error": "",
                    }
                )

                print(
                    f"[OK] {doc_id} -> "
                    f"{response.status_code} -> {output_path.name}"
                )

            except requests.RequestException as error:
                record.update(
                    {
                        "download_url_used": download_url,
                        "http_status": "",
                        "final_url": "",
                        "content_type": "",
                        "raw_path": "",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

                print(f"[ERROR] {doc_id}: {error}")

            results.append(record)

    pd.DataFrame(results).to_csv(LOG_PATH, index=False)

    print(f"\nWrote log: {LOG_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()




