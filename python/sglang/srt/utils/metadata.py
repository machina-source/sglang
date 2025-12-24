"""
Runtime metadata export utility.

This module handles the generation of a neutral, machine-readable JSON manifest
describing the runtime environment, configuration, and model artifacts.
It is designed to be stable, dependency-free (stdlib only), and secure (no secrets).
"""

import datetime
import hashlib
import json
import os
import platform
import sys
from typing import Any, Dict, List, Optional, Union

# Schema version for the emitted metadata
SCHEMA_VERSION = "0.1"
PRODUCER_NAME = "sglang"

# Keywords that trigger redaction in config values (case-insensitive)
REDACT_KEYS = {
    "key", "token", "secret", "password", "passwd", "authorization", 
    "cookie", "session", "auth"
}

def _get_producer_version() -> str:
    try:
        from sglang.version import __version__
        return __version__
    except ImportError:
        return "unknown"

def _redact_value(key: str, value: Any) -> Any:
    """Sanitize values that might contain secrets."""
    if not isinstance(value, (str, bytes)):
        return value
        
    lower_key = key.lower()
    for keyword in REDACT_KEYS:
        if keyword in lower_key:
            return "REDACTED"
            
    # Simple URL sanitization if value looks like a URL with credentials
    if isinstance(value, str) and "://" in value:
        if "@" in value:
            # simple loose check for scheme://user:pass@host
            try:
                parts = value.split("@")
                if "://" in parts[0]:
                    scheme_part = parts[0].split("://")
                    if len(scheme_part) == 2:
                        return f"{scheme_part[0]}://REDACTED@{parts[1]}"
            except Exception:
                pass
                
    return value

def _safe_serialize(value: Any) -> Any:
    """Ensure value is JSON serializable."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_safe_serialize(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _safe_serialize(v) for k, v in value.items()}
    # Fallback for complex types (Callables, etc)
    return str(value)

def _sanitize_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively sanitize a configuration dictionary."""
    sanitized = {}
    for k, v in config.items():
        # First ensure it's serializable
        safe_v = _safe_serialize(v)
        
        if isinstance(safe_v, dict):
            sanitized[k] = _sanitize_config(safe_v)
        elif isinstance(safe_v, list):
            # If list of dicts, sanitize each
            sanitized[k] = [
                _sanitize_config(x) if isinstance(x, dict) else _redact_value(str(k), x)
                for x in safe_v
            ]
        else:
            sanitized[k] = _redact_value(str(k), safe_v)
    return sanitized

def _canonical_json(obj: Any) -> str:
    """Produce a canonical JSON string for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def _compute_digest(obj: Any) -> str:
    """Compute SHA256 digest of canonical JSON representation."""
    content = _canonical_json(obj).encode("utf-8")
    return "sha256:" + hashlib.sha256(content).hexdigest()

def build_runtime_metadata(server_args: Any) -> Dict[str, Any]:
    """
    Build the runtime metadata dictionary from server arguments.
    
    Args:
        server_args: The parsed ServerArgs object (or similar namespace).
    """
    # Convert args to dict if it's not already
    args_dict = {}
    if hasattr(server_args, "__dict__"):
        args_dict = vars(server_args).copy()
    elif isinstance(server_args, dict):
        args_dict = server_args.copy()
    
    # Sanitize args
    sanitized_args = _sanitize_config(args_dict)
    
    # Compute config digest
    config_digest = _compute_digest(sanitized_args)
    
    # Basic system info
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "producer": PRODUCER_NAME,
        "producer_version": _get_producer_version(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "os": platform.system(),
            "release": platform.release(),
            "arch": platform.machine(),
        },
        "engine": {
            "name": PRODUCER_NAME,
            "version": _get_producer_version(),
        },
        "config": {
            "args": sanitized_args,
            "config_digest": config_digest,
        },
    }

    # Best-effort GPU info
    try:
        import torch
        if torch.cuda.is_available():
            metadata["runtime"] = {
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            }
            gpus = []
            for i in range(torch.cuda.device_count()):
                gpus.append({
                    "name": torch.cuda.get_device_name(i),
                    "count": 1 # Listing individual devices
                })
            metadata["gpus"] = gpus
    except ImportError:
        pass

    # Model info from args
    model_path = args_dict.get("model_path")
    if model_path:
        metadata["model"] = {
            "identifier": model_path,
            "revision": args_dict.get("revision"),
        }

    return metadata

def write_json_atomic(path: str, data: Dict[str, Any]) -> None:
    """Write JSON data to a file atomically."""
    dir_path = os.path.dirname(os.path.abspath(path))
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
        
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    
    os.rename(tmp_path, path)
