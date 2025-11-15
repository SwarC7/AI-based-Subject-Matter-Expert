import json
from pathlib import Path
from typing import Iterable, List, Union, Dict, Any

def glob_many(roots: Iterable[Path], patterns: Iterable[str]) -> List[Path]:
    out = []
    for root in roots:
        for pat in patterns:
            out.extend(sorted(root.glob(pat)))
    return out

def read_text_safe(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def write_jsonl(data: List[Dict[str, Any]], file_path: Union[str, Path]) -> None:
    """Write a list of dictionaries to a JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def read_jsonl(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read a JSONL file and return a list of dictionaries."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def safe_filename(filename: str) -> str:
    """Convert a string to a safe filename by removing or replacing invalid characters."""
    # Replace invalid characters for most file systems
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    # Remove control characters
    filename = ''.join(char for char in filename if ord(char) >= 32)
    return filename.strip()

def create_directory(path: Union[str, Path]) -> Path:
    """Create a directory and any necessary parent directories."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
