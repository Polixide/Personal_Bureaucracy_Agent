"""Build the folder of documents used in the live demo (data/demo_documents/, committed).

    python -m eval.demo_documents        (rebuilds it from the repository)

Copies the public specimens and synthetic text files that are in the repository, and generates the synthetic
PDFs and photos of eval/document_samples.py into generated/. How well they are read is measured with

    python -m eval.document_eval --label "demo check" --out docs/eval_demo_documents.md
"""
import shutil
import sys
from pathlib import Path

from config import PROJECT_ROOT
from eval.document_samples import synthetic_samples

DEMO = PROJECT_ROOT / "data" / "demo_documents"
COPIES = [
    "data/reference_samples/passport_specimen_norway.pdf",
    "data/reference_samples/passport_specimen_germany_2007.pdf",
    "data/reference_samples/entry_stamp_istanbul.pdf",
    "data/synthetic_samples/student_enrollment.txt",
    "data/synthetic_samples/insurance_invalid_date.txt",
    "data/synthetic_samples/insurance_inconsistent.txt",
]


def main() -> int:
    generated = DEMO / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    for relative in COPIES:
        shutil.copy2(PROJECT_ROOT / relative, DEMO)
    for sample in synthetic_samples(generated):
        print(sample.sample_id, "->", Path(sample.file).name)
    print(f"Demo documents in {DEMO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
