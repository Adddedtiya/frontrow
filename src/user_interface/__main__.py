"""CLI entrypoint for the Frontrow FastAPI browser dashboard."""

from __future__ import annotations

import argparse

import uvicorn

from user_interface.api import create_app


def main() -> None:
    """Start the uvicorn server for the Frontrow browser dashboard."""
    parser = argparse.ArgumentParser(description="Run Frontrow browser interface.")
    parser.add_argument("--data-dir", default="data", help="Path to runtime data directory.")
    parser.add_argument("--models-dir", default=None, help="Optional path to ONNX models.")
    parser.add_argument("--basic-det-dir", default=None, help="Optional path to basic_det dir.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8000, help="Bind TCP port.")
    args = parser.parse_args()

    app = create_app(
        data_dir=args.data_dir,
        models_dir=args.models_dir,
        basic_det_dir=args.basic_det_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
