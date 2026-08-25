from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.catalog_repository import CatalogRepository
from mcp.knowledge_base import KnowledgeBase
from mcp.repositories import JSONLCommerceRepository
from mcp.retrieval_adapter import JSONLRetrievalAdapter, catalog_product_documents


SNAPSHOT_SCHEMA_VERSION = "intelligentServer.benchmark_catalog_snapshot.v1"
COMMERCE_FILES = (
    "products.jsonl",
    "prices.jsonl",
    "inventory.jsonl",
    "orders.jsonl",
    "logistics.jsonl",
    "policies.jsonl",
)


@dataclass(frozen=True)
class BenchmarkCatalogSnapshot:
    manifest_path: Path
    snapshot_id: str
    version: str
    root_dir: Path
    catalog_path: Path
    profile_path: Path
    commerce_dir: Path
    content_sha256: str
    files: dict[str, str]

    def make_repositories(self) -> tuple[JSONLCommerceRepository, CatalogRepository]:
        self.validate()
        return JSONLCommerceRepository(self.commerce_dir), CatalogRepository(self.catalog_path, self.profile_path)

    def make_knowledge_base(self) -> KnowledgeBase:
        self.validate()
        fallback = JSONLRetrievalAdapter(
            [
                *catalog_product_documents(self.catalog_path),
                *_policy_documents(self.commerce_dir / "policies.jsonl"),
            ]
        )
        return KnowledgeBase(
            fallback=fallback,
            use_chroma=False,
            configured_backend="jsonl",
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "snapshot_id": self.snapshot_id,
            "version": self.version,
            "manifest_path": str(self.manifest_path),
            "content_sha256": self.content_sha256,
            "file_count": len(self.files),
        }

    def validate(self) -> None:
        actual = _snapshot_digest(self.root_dir, self.files)
        if actual != self.content_sha256:
            raise ValueError("snapshot_file_hash_mismatch")


def create_benchmark_catalog_snapshot(
    *,
    source_catalog_path: str | Path,
    source_profile_path: str | Path | None,
    source_commerce_dir: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
    snapshot_id: str,
    version: str,
) -> Path:
    """Copy a complete read-only commerce world into a benchmark-owned directory."""
    target_root = Path(output_dir).resolve()
    catalog_source = Path(source_catalog_path).resolve()
    profile_source = Path(source_profile_path).resolve() if source_profile_path is not None else None
    commerce_source = Path(source_commerce_dir).resolve()
    if not snapshot_id.strip() or not version.strip():
        raise ValueError("snapshot_id and version are required")
    if not catalog_source.is_file() or not commerce_source.is_dir():
        raise FileNotFoundError("benchmark snapshot source is missing")
    if target_root.exists() and any(target_root.iterdir()):
        raise ValueError("benchmark snapshot output directory must be empty")

    catalog_target = target_root / "catalog" / "products.jsonl"
    profile_target = target_root / "catalog" / "recommendation_profiles.jsonl"
    commerce_target = target_root / "commerce"
    catalog_target.parent.mkdir(parents=True, exist_ok=True)
    commerce_target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(catalog_source, catalog_target)
    if profile_source is not None and profile_source.is_file():
        shutil.copyfile(profile_source, profile_target)
    else:
        profile_target.write_text("", encoding="utf-8")
    for name in COMMERCE_FILES:
        source = commerce_source / name
        target = commerce_target / name
        if source.is_file():
            shutil.copyfile(source, target)
        else:
            target.write_text("", encoding="utf-8")

    files = _file_hashes(target_root)
    manifest = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "snapshot_id": snapshot_id,
        "version": version,
        "catalog_path": "catalog/products.jsonl",
        "profile_path": "catalog/recommendation_profiles.jsonl",
        "commerce_dir": "commerce",
        "files": files,
        "content_sha256": _snapshot_digest(target_root, files),
        "source": {
            "catalog_path": str(catalog_source),
            "profile_path": str(profile_source) if profile_source else None,
            "commerce_dir": str(commerce_source),
        },
        "runtime_contract": {
            "read_only": True,
            "production_chat_must_not_load_snapshot": True,
            "forbidden_inputs": [
                "case.expected",
                "case.expected.allowed_products",
                "case.expected.reference_answers",
            ],
        },
    }
    target_manifest_path = Path(manifest_path).resolve() if manifest_path is not None else target_root / "manifest.json"
    manifest["snapshot_root"] = _manifest_relative_or_absolute(target_manifest_path.parent, target_root)
    target_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    target_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target_manifest_path


def load_benchmark_catalog_snapshot(path: str | Path) -> BenchmarkCatalogSnapshot:
    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("invalid_benchmark_snapshot_manifest")
    files = payload.get("files")
    if not isinstance(files, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in files.items()):
        raise ValueError("invalid_benchmark_snapshot_files")
    root_value = payload.get("snapshot_root", ".")
    root_dir = _resolve_snapshot_path(manifest_path.parent, root_value)
    snapshot = BenchmarkCatalogSnapshot(
        manifest_path=manifest_path,
        snapshot_id=str(payload.get("snapshot_id") or ""),
        version=str(payload.get("version") or ""),
        root_dir=root_dir,
        catalog_path=root_dir / str(payload.get("catalog_path") or ""),
        profile_path=root_dir / str(payload.get("profile_path") or ""),
        commerce_dir=root_dir / str(payload.get("commerce_dir") or ""),
        content_sha256=str(payload.get("content_sha256") or ""),
        files=dict(files),
    )
    if not snapshot.snapshot_id or not snapshot.version or not snapshot.catalog_path.is_file() or not snapshot.commerce_dir.is_dir():
        raise ValueError("invalid_benchmark_snapshot_manifest")
    snapshot.validate()
    return snapshot


def _file_hashes(root_dir: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root_dir)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root_dir.rglob("*.jsonl"))
    }


def _snapshot_digest(root_dir: Path, files: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for relative_path, expected_hash in sorted(files.items()):
        path = root_dir / relative_path
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        digest.update(f"{relative_path}\0{actual_hash}\n".encode("utf-8"))
    return digest.hexdigest()


def _policy_documents(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    docs: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not item.get("policy_id"):
            continue
        docs.append(
            {
                "doc_id": str(item["policy_id"]),
                "source": "policy",
                "doc_type": "policy",
                "snippet": f"{item.get('title', '')} {item.get('content', '')}".strip(),
                "updated_at": item.get("updated_at"),
                "metadata": item,
            }
        )
    return docs


def _manifest_relative_or_absolute(manifest_parent: Path, target_root: Path) -> str:
    try:
        return str(target_root.relative_to(manifest_parent)) or "."
    except ValueError:
        return str(target_root)


def _resolve_snapshot_path(base_dir: Path, value: Any) -> Path:
    path = Path(str(value or "."))
    return path if path.is_absolute() else (base_dir / path).resolve()


__all__ = [
    "BenchmarkCatalogSnapshot",
    "COMMERCE_FILES",
    "SNAPSHOT_SCHEMA_VERSION",
    "create_benchmark_catalog_snapshot",
    "load_benchmark_catalog_snapshot",
]
