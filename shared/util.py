import os
import re
import shutil
import datetime
import logging
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger(__name__)

timestamp = lambda: datetime.datetime.now(ZoneInfo("America/New_York")).isoformat(
    timespec="milliseconds"
)


def passage_to_slug(passage: str) -> str:
    """Convert a Bible passage reference into a filename-safe slug.

    Examples:
        "1 Corinthians 9:24-27" -> "1cori9_24_27"
        "Ruth 3" -> "ruth3"
    """
    text = (passage or "").strip().lower()
    if not text:
        return "passage"

    text = text.replace(":", "_").replace("-", "_")
    text = re.sub(r"[^\w\s_]", "", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "passage"


class FileManager:
    """Manage reading supported files from a directory.

    Args:
        directory_path: Path to the directory that will be scanned for files.

    Attributes:
        directory_path: Resolved `Path` object for the target directory.
        supported_extensions: Set of file extensions that will be read.
    """

    def __init__(self, directory_path: str):
        self.directory_path = Path(directory_path)
        self.supported_extensions = {".md"}

    def list_files(self) -> List[str]:
        """Return names of supported files in the directory.

        This returns the relative file paths (relative to the
        `directory_path`) for all files that match `supported_extensions`.
        """
        files_content = self.read_directory_files()
        return list(files_content.keys())

    def read_directory_files(
        self, supported_extensions: set = None, prefix: str = None
    ) -> Dict[str, str]:
        """Read and return contents of supported files with optional filters.

        Scans `directory_path` recursively and reads files that match the
        specified criteria:
        - File extension must be in `supported_extensions` (defaults to instance setting)
        - File name must start with `prefix` if provided (optional filter)

        Args:
            supported_extensions: Set of file extensions to read (e.g., {'.md', '.txt'}).
                                If None, uses `self.supported_extensions`.
            prefix: Optional filename prefix to filter results. Only files whose
                basename starts with this prefix will be included. If None, no
                prefix filtering is applied.

        Returns:
            A mapping from the relative file path (as a string) to the file
            contents.

        Raises:
            ValueError: If `directory_path` does not exist.
        """
        files_content: Dict[str, str] = {}

        # Use provided extensions or fall back to instance default
        extensions = (
            supported_extensions
            if supported_extensions is not None
            else self.supported_extensions
        )

        if not self.directory_path.exists():
            raise ValueError(f"Directory {self.directory_path} does not exist")

        for file_path in self.directory_path.rglob("*"):
            if file_path.is_file() and file_path.suffix in extensions:
                # Check prefix filter if provided
                if prefix is not None and not file_path.name.startswith(prefix):
                    continue

                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        relative_path = file_path.relative_to(self.directory_path)
                        files_content[str(relative_path)] = f.read()
                except Exception as e:
                    logger.error(f"{timestamp()} - Error reading {file_path}: {e}")

        return files_content

    def create_context_from_files(self, files_content: Dict[str, str]) -> str:
        """Assemble a human-readable context string from file contents.

        The returned string contains separators and filename markers so it is
        easy to inspect or feed into downstream processing.

        Args:
            files_content: Mapping from filename to content as produced by
                `read_directory_files`.

        Returns:
            A single string containing all files with clear separators.
        """
        context = "=== FILES IN DIRECTORY ===\n\n"

        for filename, content in files_content.items():
            context += f"--- FILE: {filename} ---\n"
            context += content
            context += f"\n--- END OF {filename} ---\n\n"

        return context


def save_to_file(filename: str, content: str):
    """saves content to file"""
    try:
        # backup file if it exists
        if os.path.isfile(filename):
            backup_file(filename)

        # save file
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(
            f"✅ {timestamp()} - Successfully saved contents to: **{filename}**"
        )

    except IOError as e:
        logger.info(f"\n❌ {timestamp()} - ERROR: Could not write to file {filename}.")
        logger.error(f"{timestamp()} - System Error: {e}")


def backup_file(file_path):
    """
    Check if a file exists and rename it with versioning if it does.

    Args:
        file_path (str): Full path to the file

    Returns:
        bool: True if file was renamed, False if file doesn't exist

    Raises:
        FileNotFoundError: If directory doesn't exist
        PermissionError: If no write permissions
    """
    # Extract directory and filename
    directory = os.path.dirname(file_path)
    filename = os.path.basename(file_path)

    # If no directory specified, use current directory
    if not directory:
        directory = "."

    # Check if directory exists
    if not os.path.exists(directory):
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    # Check if we have write permissions
    if not os.access(directory, os.W_OK):
        raise PermissionError(f"No write permission for directory: {directory}")

    # Check if file exists
    if not os.path.exists(file_path):
        return False

    # Split filename into name and extension
    name_parts = filename.rsplit(".", 1)
    if len(name_parts) == 2:
        base_name, extension = name_parts
        extension = "." + extension
    else:
        base_name = filename
        extension = ""

    # Find all existing versioned files
    # FIXED: Pattern now correctly matches files that END with .bak
    # Before: rf"^{re.escape(base_name)}-v(\d{{2}})(?:{re.escape(extension)})?$"
    # After: Added \.bak$ to match the .bak extension that gets added
    version_pattern = re.compile(
        rf"^{re.escape(base_name)}-v(\d{{2}})(?:{re.escape(extension)})?\.bak$"
    )
    existing_versions = []

    try:
        for file in os.listdir(directory):
            match = version_pattern.match(file)
            if match:
                version_num = int(match.group(1))
                existing_versions.append(version_num)

    except PermissionError:
        raise PermissionError(f"No read permission for directory: {directory}")

    # Determine next version number
    if existing_versions:
        next_version = max(existing_versions) + 1
    else:
        next_version = 1

    # Check if version number exceeds limit (v99)
    if next_version > 99:
        raise ValueError(f"Version number limit exceeded (max v99)")

    # Create new filename with version
    new_filename = f"{base_name}-v{next_version:02d}{extension}.bak"
    new_file_path = os.path.join(directory, new_filename)

    # Rename the file
    try:
        os.rename(file_path, new_file_path)
        logger.info(f"{timestamp()} - Renamed: {filename} -> {new_filename}")
        return True
    except PermissionError:
        raise PermissionError(f"No permission to rename file: {file_path}")
    except Exception as e:
        raise Exception(f"Failed to rename file: {str(e)}")


def load_files_to_attrs(obj, dir_map, mappings, model):
    """
    Generic utility that maps file templates to object attributes.
    """
    for key, (file_template, attr_name) in mappings.items():
        # 1. Fill the template with the model name (if {model} is present)
        filename = file_template.format(model=model)

        # 2. Get the directory for this specific key
        directory = dir_map.get(key, ".")
        filepath = os.path.join(directory, filename)

        # 3. Attempt to load
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                setattr(obj, attr_name, f.read())
                logger.info(
                    f"{timestamp()} - Successfully loaded '{attr_name}' from {filename}"
                )
        except FileNotFoundError:
            logger.warning(
                f"{timestamp()} - File not found: {filepath} (Model: {model})"
            )


def migrate_legacy_file(new_path: str, legacy_paths: List[str]) -> bool:
    """Copy first existing legacy file to ``new_path`` when new file is missing.

    Returns True when migration occurred, False otherwise.
    """
    if os.path.exists(new_path):
        return False

    source_path = next((path for path in legacy_paths if os.path.exists(path)), None)
    if not source_path:
        return False

    try:
        os.makedirs(os.path.dirname(new_path), exist_ok=True)
        shutil.copy2(source_path, new_path)
        logger.info(
            f"{timestamp()} - Migrated legacy output: {source_path} -> {new_path}"
        )
        return True
    except Exception as e:
        logger.error(
            f"{timestamp()} - Failed to migrate legacy output from {source_path} to {new_path}: {e}"
        )
        raise
