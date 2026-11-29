import argparse
import sys
import logging
from pathlib import Path
from typing import List, Optional

from .. import __version__

logger = logging.getLogger(__name__)


OCR_BACKEND_CHOICES = ["auto", "kraken", "tesseract", "easyocr", "ollama", "mistral"]


def _vdi_config(args) -> dict:
    """Build the UniversalVDI config from extract/run CLI arguments."""
    backend = args.ocr_backend if args.ocr_backend != "auto" else "kraken"
    stream_a_config = {}
    if backend == "ollama" and getattr(args, "ocr_model", None):
        stream_a_config["model"] = args.ocr_model
    return {
        "vdi": {
            "stream_a": backend,
            "stream_b": "mistral",
            "stream_a_config": stream_a_config,
            "workers": getattr(args, "workers", None),
        }
    }


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="ottominer",
        description="Ottoman Miner - Text Mining Toolkit for Ottoman Turkish",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose output"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    _add_extract_subparser(subparsers)
    _add_analyze_subparser(subparsers)
    _add_visualize_subparser(subparsers)
    _add_run_subparser(subparsers)

    return parser


def _add_extract_subparser(subparsers):
    """Add the extract subcommand."""
    extract_parser = subparsers.add_parser(
        "extract", help="Extract text from PDF documents"
    )
    extract_parser.add_argument(
        "-i", "--input", type=Path, required=True, help="Input PDF file or directory"
    )
    extract_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    extract_parser.add_argument(
        "--ocr", action="store_true", help="Enable OCR for image-based PDFs"
    )
    extract_parser.add_argument(
        "--ocr-backend",
        choices=OCR_BACKEND_CHOICES,
        default="auto",
        help="OCR backend for scanned pages (default: auto = kraken)",
    )
    extract_parser.add_argument(
        "--ocr-model",
        default="deepseek-ocr",
        help="Ollama model for OCR (default: deepseek-ocr)",
    )
    extract_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of OCR worker processes (default: half the CPU cores)",
    )


def _add_analyze_subparser(subparsers):
    """Add the analyze subcommand."""
    analyze_parser = subparsers.add_parser("analyze", help="Analyze extracted text")
    analyze_parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Text (.txt) or JSON file, or a directory of them, from extract",
    )
    analyze_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    analyze_parser.add_argument(
        "--analyzers",
        type=str,
        default="all",
        help="Comma-separated analyzers: semantic,morphology,genre,similarity (default: all)",
    )
    analyze_parser.add_argument(
        "--embeddings",
        action="store_true",
        help="Use embeddings for similarity (requires sentence-transformers)",
    )


def _add_visualize_subparser(subparsers):
    """Add the visualize subcommand."""
    visualize_parser = subparsers.add_parser(
        "visualize", help="Generate visualizations from analysis results"
    )
    visualize_parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Input JSON file or directory from analyze",
    )
    visualize_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    visualize_parser.add_argument(
        "--html",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate HTML report (default: on; --no-html to skip)",
    )
    visualize_parser.add_argument(
        "--figures", action="store_true", help="Generate static figures (PNG/PDF)"
    )
    visualize_parser.add_argument(
        "--dpi", type=int, default=300, help="DPI for static figures (default: 300)"
    )


def _add_run_subparser(subparsers):
    """Add the run subcommand (full pipeline)."""
    run_parser = subparsers.add_parser(
        "run", help="Run full pipeline: extract → analyze → visualize"
    )
    run_parser.add_argument(
        "-i", "--input", type=Path, required=True, help="Input PDF file or directory"
    )
    run_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="Output directory (default: output)",
    )
    run_parser.add_argument(
        "--analyzers",
        type=str,
        default="all",
        help="Comma-separated analyzers (default: all)",
    )
    run_parser.add_argument(
        "--ocr", action="store_true", help="Enable OCR for image-based PDFs"
    )
    run_parser.add_argument(
        "--ocr-backend",
        choices=OCR_BACKEND_CHOICES,
        default="auto",
        help="OCR backend for scanned pages (default: auto = kraken)",
    )
    run_parser.add_argument(
        "--html",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate HTML report (default: on; --no-html to skip)",
    )
    run_parser.add_argument(
        "--figures", action="store_true", help="Generate static figures"
    )
    run_parser.add_argument(
        "--dpi", type=int, default=300, help="DPI for static figures (default: 300)"
    )
    run_parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of OCR worker processes (default: half the CPU cores)",
    )


def cmd_extract(args) -> int:
    """Execute the extract command."""
    from ..extractors.universal import UniversalVDI

    input_path = args.input
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    config = _vdi_config(args)

    pdf_files = _collect_pdf_files(input_path)
    if not pdf_files:
        print(f"No PDF files found in {input_path}")
        return 1

    print(f"Extracting text from {len(pdf_files)} PDF(s) using UniversalVDI...")

    extractor = UniversalVDI(config)
    results = extractor.batch_extract(pdf_files)

    successful = sum(1 for v in results.values() if v)
    
    # Save the output files
    for file_path, text in results.items():
        if text:
            # We assume extractors know how to save but we can just save it directly here
            # using BaseExtractor's save_output method which may be inherited
            out_file = output_dir / f"{Path(file_path).stem}.txt"
            out_file.write_text(text, encoding="utf-8")

    print(f"Extracted {successful}/{len(pdf_files)} documents")

    return 0


def cmd_analyze(args) -> int:
    """Execute the analyze command."""
    from ..pipeline import Pipeline
    from ..analyzers.base import AnalyzedDocument, TokenizedDocument
    import json

    input_path = args.input
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.analyzers == "all":
        analyzers = None
    else:
        analyzers = [a.strip() for a in args.analyzers.split(",")]

    input_files = _collect_analyze_inputs(input_path)
    if not input_files:
        print(f"No .txt or .json files found in {input_path}")
        print("Run 'ottominer extract' first or provide its output.")
        return 1

    print(f"Analyzing {len(input_files)} document(s)...")

    pipeline = Pipeline(
        output_dir=output_dir, analyzers=analyzers, use_embeddings=args.embeddings
    )

    docs = []
    for f in input_files:
        try:
            if f.suffix.lower() == ".txt":
                data = {"raw_text": f.read_text(encoding="utf-8")}
            else:
                data = json.loads(f.read_text(encoding="utf-8"))

            source_path = data.get("source_path", str(f))
            raw_text = data.get("raw_text", "")
            if data.get("tokens"):
                tok = TokenizedDocument(
                    source_path=source_path,
                    raw_text=raw_text,
                    tokens=data.get("tokens", []),
                    lemmas=data.get("lemmas", []),
                    offsets=[tuple(o) for o in data.get("offsets", [])],
                    filtered_tokens=data.get("filtered_tokens", []),
                )
            else:
                # plain extracted text: tokenize it here
                tok = pipeline._tokenizer.tokenize(source_path=source_path, text=raw_text)
            docs.append(AnalyzedDocument(tokenized=tok))
        except Exception as e:
            print(f"Warning: Could not load {f}: {e}")

    for doc in docs:
        pipeline._process_one_direct(doc)

    if "similarity" in (analyzers or ["similarity"]):
        pipeline._similarity.compute_batch(docs)

    for doc in docs:
        pipeline._save_json(doc)

    print(f"Analyzed {len(docs)} document(s)")
    return 0


def cmd_visualize(args) -> int:
    """Execute the visualize command."""
    import json

    input_path = args.input
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = _collect_json_files(input_path)
    if not json_files:
        print(f"No JSON files found in {input_path}")
        return 1

    docs = []
    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            docs.append(data)
        except Exception as e:
            print(f"Warning: Could not load {jf}: {e}")

    if args.html:
        from ..visualizers.html_report import generate_html_report

        report_path = generate_html_report(docs, output_dir)
        print(f"HTML report: {report_path}")

    if args.figures:
        from ..visualizers.static_figures import generate_figures

        figure_paths = generate_figures(docs, output_dir, dpi=args.dpi)
        print(f"Generated {len(figure_paths)} figures")

    return 0


def cmd_run(args) -> int:
    """Execute the full pipeline."""
    from ..pipeline import Pipeline

    input_path = args.input
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = _collect_pdf_files(input_path)
    if not pdf_files:
        print(f"No PDF files found in {input_path}")
        return 1

    if args.analyzers == "all":
        analyzers = None
    else:
        analyzers = [a.strip() for a in args.analyzers.split(",")]

    # Pipeline hands this straight to UniversalVDI, which reads the "vdi" key
    config = _vdi_config(args)

    print(f"Processing {len(pdf_files)} PDF(s)...")

    pipeline = Pipeline(
        output_dir=output_dir,
        analyzers=analyzers,
        extractor_config=config,
    )

    results = pipeline.run(pdf_files)

    successful = sum(1 for r in results if r is not None)
    print(f"Processed {successful}/{len(pdf_files)} documents")

    if args.html or args.figures:
        import json

        docs = []
        for jf in output_dir.glob("*.json"):
            try:
                docs.append(json.loads(jf.read_text(encoding="utf-8")))
            except Exception:
                pass

        if args.html:
            from ..visualizers.html_report import generate_html_report

            report_path = generate_html_report(docs, output_dir)
            print(f"HTML report: {report_path}")

        if args.figures:
            from ..visualizers.static_figures import generate_figures

            figure_paths = generate_figures(docs, output_dir, dpi=args.dpi)
            print(f"Generated {len(figure_paths)} figures")

    return 0


def _collect_pdf_files(path: Path) -> List[Path]:
    """Collect PDF files from a path."""
    if path.is_file():
        return [path] if path.suffix.lower() == ".pdf" else []
    return list(path.glob("*.pdf"))


def _collect_analyze_inputs(path: Path) -> List[Path]:
    """Collect extract output (.txt) and/or earlier analysis output (.json).

    When a directory has both ``doc.txt`` and ``doc.json`` (extract and
    analyze writing to the same folder), the JSON one wins so a document
    isn't analyzed twice.
    """
    if path.is_file():
        return [path] if path.suffix.lower() in (".txt", ".json") else []
    by_stem = {f.stem: f for f in sorted(path.glob("*.txt"))}
    by_stem.update({f.stem: f for f in sorted(path.glob("*.json"))})
    return [by_stem[k] for k in sorted(by_stem)]


def _collect_json_files(path: Path) -> List[Path]:
    """Collect JSON files from a path."""
    if path.is_file():
        return [path] if path.suffix.lower() == ".json" else []
    return list(path.glob("*.json"))


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")

    # The package logger already has its own console handler; letting it
    # propagate to the root handler above printed every message twice.
    from ..utils.logger import setup_logger
    pkg_logger = setup_logger("ottominer")
    pkg_logger.setLevel(level)
    pkg_logger.propagate = False

    if args.command is None:
        parser.print_help()
        return 0

    commands = {
        "extract": cmd_extract,
        "analyze": cmd_analyze,
        "visualize": cmd_visualize,
        "run": cmd_run,
    }

    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
