from __future__ import annotations

import argparse
import json
from pathlib import Path

from mcp.catalog_repository import CatalogRepository
from mcp.product_family_retriever import (
    LocalBGEEmbedder,
    ProductFamilySemanticIndex,
    family_documents_from_repository,
)


def family_documents_from_catalog(
    catalog_path: str | Path,
    profile_path: str | Path | None = None,
) -> list[dict]:
    """Build one semantic document per catalog family while retaining SKU variants."""
    repository = CatalogRepository(catalog_path, profile_path)
    return family_documents_from_repository(repository)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the explicit product-family Chroma semantic index.")
    parser.add_argument("--catalog-path", required=True)
    parser.add_argument("--profile-path")
    parser.add_argument("--chroma-path", required=True)
    parser.add_argument("--model", default="BAAI/bge-m3")
    parser.add_argument(
        "--model-id",
        default="BAAI/bge-m3",
        help="Stable model identity stored in the index; independent of the local load path.",
    )
    parser.add_argument("--device")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Enable the explicit index write. Without this flag the command refuses to write.",
    )
    args = parser.parse_args()
    if not args.write:
        raise SystemExit("refusing semantic index write: pass --write explicitly")

    documents = family_documents_from_catalog(args.catalog_path, args.profile_path)
    store = ProductFamilySemanticIndex(
        chroma_path=args.chroma_path,
        embedder=LocalBGEEmbedder(args.model, device=args.device),
        model_id=args.model_id,
    )
    audit = store.build(documents, allow_write=True)
    print(json.dumps(audit.__dict__, ensure_ascii=False, indent=2))
    if not audit.complete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
