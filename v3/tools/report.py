import json
from core import R, V, read


def main():
    data = {
        k: read(R / (k + ".json"))
        for k in ("device", "throughput", "job_final", "test_results", "reserve_results")
    }
    text = (V / "docs/report.html").read_text(encoding="utf8")
    (V / "FlightLens.html").write_text(
        text.replace("__STATS__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
