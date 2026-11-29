<p align="center">
  <img src="items/readme_logo.png" alt="Ottoman NLP Toolkit Logo" width="225" style="margin-right: 20px;"/>
  <img src="items/boun.png" alt="Boğaziçi University Logo" width="225" style="margin-left: 20px;"/>
</p>
<p align="center">
  <em>Ottoman NLP</em>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <em>Boğaziçi BUCOLIN Lab</em>
</p>


# Ottoman Miner

[![tests](https://github.com/cdliai/ottominer/actions/workflows/tests.yml/badge.svg)](https://github.com/cdliai/ottominer/actions/workflows/tests.yml)

A comprehensive text mining and analysis toolkit tailored for Ottoman archival documents, developed by the BUCOLIN Lab at Boğaziçi University.

## Overview

Ottoman Miner is an integral component of the Ottoman NLP project, engineered to transform the processing and analysis of Ottoman Turkish texts. This toolkit effectively addresses the inherent challenges associated with text extraction and analysis from historical Ottoman documents, equipping researchers with advanced tools for digital Ottoman studies.

## Features

- **Advanced PDF Processing**: Specialized extraction techniques optimized for Ottoman archival documents.
- **Intelligent Text Mining**: Pattern recognition algorithms tailored for Ottoman Turkish.
- **Parallel Processing**: Efficiently manages large historical collections through concurrent processing.
- **Semantic Analysis**: Comprehensive tools designed to interpret Ottoman linguistic patterns.
- **Progress Monitoring**: Real-time tracking of processing status with detailed logging capabilities.
- **Resource Optimization**: Intelligent management of system resources to enhance performance.
- **Configurable Workflows**: Flexible processing pipelines adaptable to various research needs.

## Installation

Python 3.11+ is recommended.

```bash
git clone https://github.com/cdliai/ottominer.git
cd ottominer
pip install -e .
```

Optional extras:

```bash
pip install -e ".[ocr]"         # Surya OCR for scanned documents
pip install -e ".[ollama]"      # local vision-LLM OCR through Ollama
pip install -e ".[embeddings]"  # sentence-transformers for document similarity
pip install -e ".[dev]"         # test and lint tooling
```

## Quick Start

### Command line

```bash
# extract -> analyze -> report, in one go
ottominer run -i path/to/documents/ -o output/ --html

# or step by step
ottominer extract -i path/to/documents/ -o output/
ottominer analyze -i output/ --analyzers semantic,genre
```

Each document ends up as a JSON file in `output/`; `--html` also writes
`output/report.html`.

### Python

```python
from ottominer.pipeline import Pipeline

pipeline = Pipeline(output_dir="output", analyzers=["semantic", "genre"])
[doc] = pipeline.run(["ferman.pdf"])

doc.register          # "formal"
doc.genre_scores      # {"honorific_density": 0.06, "official_doc_density": 0.06, ...}
doc.semantic_labels   # {"vezir": ["political"], ...}
```

Native-text PDFs are read directly; scanned pages go through the dual-stream
OCR extractor (`ottominer.extractors.UniversalVDI`).

## Project Structure

```
ottominer/
├── analyzer/    # Components for Ottoman text analysis
├── cli/         # Command-line interface tools
├── core/        # Core functionalities of the toolkit
├── extractors/  # Document extraction utilities
├── utils/       # Auxiliary utility functions
└── tests/       # Comprehensive test suite
```

## Configuration

- **Command-line arguments**: see `ottominer <command> --help`.
- **Configuration file**: `~/.ottominer/config/config.json`, created with defaults on first run.
- **`OTTOMINER_HOME`**: where ottominer keeps its config, logs and cache
  (default `~/.ottominer`). Logs, cache and output are never written inside the
  installed package, so read-only installs work.

## Development and Testing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute and test the project.

## Contributing

Contributions from researchers and developers are highly encouraged. To contribute:

    Fork the repository.
    Create a feature branch: `git checkout -b feature-name`
    Commit your changes: `git commit -am 'Add new feature'`
    Push to the branch: `git push origin feature-name`
    Submit a pull request.

## Citation

If you use Ottoman Miner in your research, please cite the following paper:

```
@inproceedings{karagoz2024towards,
  title={Towards a Clean Text Corpus for Ottoman Turkish},
  author={Karagöz, Fatih Burak and Doğan, Berat and Özateş, Şaziye Betül},
  booktitle={Proceedings of the First Workshop on Natural Language Processing for Turkic Languages (SIGTURK 2024)},
  pages={62},
  year={2024},
  month={August},
  address={Bangkok, Thailand},
  publisher={ACL}
}
```
Acknowledgments

    BUCOLIN Lab, Boğaziçi University
    Digital Ottoman Studies Initiative
    Contributors and Researchers in Ottoman studies
    Open-Source NLP Community

Contact

    Project Manager: Şaziye Betül Özateş
    Project Lead: Fatih Burak Karagöz
    Repository: cdliai/ottominer
    Maintained by: CDLI (https://github.com/cdliai)


© 2023 Ottoman NLP Project, Boğaziçi University. All rights reserved.