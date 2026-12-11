"""CLI Runner for FinGuard-XAI FastAPI Microservice.

Launches Uvicorn ASGI server with configurable host, port, and reload options.

Usage:
    python ml-service/scripts/run_service.py --host 127.0.0.1 --port 8000
    python ml-service/scripts/run_service.py --reload
"""

import argparse
from pathlib import Path
import sys
import uvicorn

# Ensure ml-service/src is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
src_dir = project_root / "ml-service" / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))


def main():
    parser = argparse.ArgumentParser(
        description="FinGuard-XAI FastAPI ML Inference Service Runner"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Network interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print(" FinGuard-XAI: Explainable Credit Card Fraud Detection Microservice")
    print("=" * 70)
    print(f" Binding: http://{args.host}:{args.port}")
    print(f" OpenAPI Docs: http://{args.host}:{args.port}/docs")
    print(f" Health Check: http://{args.host}:{args.port}/health")
    print(f" Model Catalog: http://{args.host}:{args.port}/models")
    print("=" * 70)

    uvicorn.run(
        "api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers if not args.reload else None,
        app_dir=str(src_dir),
    )


if __name__ == "__main__":
    main()
