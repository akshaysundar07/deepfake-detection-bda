#!/usr/bin/env python3
"""
Enhanced WebHDFS Client for Large Data Uploads (1TB+)
Now with a helper to download a Kaggle dataset ZIP via kaggle CLI,
and stream-unzip its contents directly into HDFS (so HDFS receives
the extracted files, not the archive).

Usage:
  - Ensure `kaggle` CLI is installed and ~/.kaggle/kaggle.json exists.
  - Run this script. It will attempt to ingest the Kaggle dataset
    'awsaf49/artifact-dataset' into /user/root/data/artifact-dataset in HDFS.
"""

import requests
import json
import os
import re
import hashlib
import time
import zipfile
import tarfile
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, Generator, List, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta

# ============================================================
# Configuration
# ============================================================

# If running OUTSIDE Docker (from your host machine):
HDFS_HOST = 'localhost'
WEBHDFS_PORT = '9870'

# If running INSIDE Docker (e.g., from python-lab container):
# HDFS_HOST = 'namenode'
# WEBHDFS_PORT = '9870'

HDFS_USER = 'root'

# Upload settings
CHUNK_SIZE = 128 * 1024 * 1024  # 128MB chunks for large files
MAX_PARALLEL_UPLOADS = 4         # Number of parallel file uploads
BUFFER_SIZE = 8 * 1024 * 1024    # 8MB read buffer

# ============================================================
# Progress Tracking
# ============================================================

@dataclass
class UploadProgress:
    """Track upload progress for a file."""
    filename: str
    total_bytes: int
    uploaded_bytes: int = 0
    start_time: float = 0
    
    def start(self):
        self.start_time = time.time()
    
    @property
    def percent(self) -> float:
        if self.total_bytes == 0:
            return 100.0
        return (self.uploaded_bytes / self.total_bytes) * 100
    
    @property
    def speed_mbps(self) -> float:
        elapsed = time.time() - self.start_time
        if elapsed == 0:
            return 0
        return (self.uploaded_bytes / (1024 * 1024)) / elapsed
    
    @property
    def eta_seconds(self) -> float:
        if self.speed_mbps == 0:
            return float('inf')
        remaining_mb = (self.total_bytes - self.uploaded_bytes) / (1024 * 1024)
        return remaining_mb / self.speed_mbps
    
    def __str__(self) -> str:
        eta = timedelta(seconds=int(self.eta_seconds)) if self.eta_seconds != float('inf') else "∞"
        return (f"{self.filename}: {self.percent:.1f}% "
                f"({self.uploaded_bytes / (1024**3):.2f}/{self.total_bytes / (1024**3):.2f} GB) "
                f"@ {self.speed_mbps:.1f} MB/s, ETA: {eta}")


class ProgressTracker:
    """Global progress tracker for all uploads."""
    
    def __init__(self):
        self.files: Dict[str, UploadProgress] = {}
        self.total_bytes = 0
        self.uploaded_bytes = 0
        self.start_time = time.time()
    
    def add_file(self, filename: str, size: int) -> UploadProgress:
        progress = UploadProgress(filename=filename, total_bytes=size)
        self.files[filename] = progress
        self.total_bytes += size
        return progress
    
    def update(self, filename: str, bytes_uploaded: int):
        if filename in self.files:
            self.files[filename].uploaded_bytes = bytes_uploaded
            self.uploaded_bytes = sum(f.uploaded_bytes for f in self.files.values())
    
    def print_status(self):
        elapsed = time.time() - self.start_time
        speed = (self.uploaded_bytes / (1024 * 1024)) / elapsed if elapsed > 0 else 0
        percent = (self.uploaded_bytes / self.total_bytes * 100) if self.total_bytes > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Total Progress: {percent:.1f}% "
              f"({self.uploaded_bytes / (1024**3):.2f}/{self.total_bytes / (1024**3):.2f} GB)")
        print(f"Speed: {speed:.1f} MB/s")
        print(f"{'='*60}\n")


# ============================================================
# Streaming WebHDFS Client
# ============================================================

class StreamingWebHDFSClient:
    """
    WebHDFS client optimized for large file uploads.
    Supports streaming, chunking, and resume.
    """
    
    def __init__(self, host: str, port: str, user: str):
        self.host = host
        self.port = port
        self.user = user
        self.base_url = f"http://{host}:{port}/webhdfs/v1"
        self.session = requests.Session()
        # Increase connection pool for parallel uploads
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=MAX_PARALLEL_UPLOADS * 2,
            pool_maxsize=MAX_PARALLEL_UPLOADS * 2
        )
        self.session.mount('http://', adapter)
    
    def _normalize_redirect_url(self, url: str) -> str:
        """Fix DataNode hostname in redirect URL."""
        return re.sub(r'http://[^:/]+:(\d+)', f'http://{self.host}:\\1', url)
    
    def _get_redirect_url(self, method: str, path: str, op: str, 
                          params: Optional[Dict] = None) -> str:
        """Get the redirect URL for a write operation."""
        if not path.startswith('/'):
            path = '/' + path
        
        url = f"{self.base_url}{path}"
        request_params = {'op': op, 'user.name': self.user}
        if params:
            request_params.update(params)
        
        response = self.session.request(
            method, url,
            params=request_params,
            allow_redirects=False
        )
        
        if response.status_code == 307:
            redirect_url = response.headers.get('Location')
            if redirect_url:
                return self._normalize_redirect_url(redirect_url)
        
        response.raise_for_status()
        return url
    
    def create_file_streaming(self, hdfs_path: str, 
                              data_generator: Generator[bytes, None, None],
                              total_size: int,
                              overwrite: bool = True,
                              progress_callback: Optional[Callable[[int], None]] = None) -> bool:
        """
        Stream data directly to HDFS without loading into memory.
        
        Args:
            hdfs_path: HDFS destination path
            data_generator: Generator yielding bytes chunks
            total_size: Total size in bytes (for progress tracking)
            overwrite: Whether to overwrite existing file
            progress_callback: Called with bytes uploaded so far
        
        Returns:
            True if successful
        """
        params = {'overwrite': 'true' if overwrite else 'false'}
        redirect_url = self._get_redirect_url('PUT', hdfs_path, 'CREATE', params)
        
        # Wrap generator with progress tracking
        uploaded = [0]  # Use list to allow mutation in nested function
        
        def progress_generator():
            for chunk in data_generator:
                uploaded[0] += len(chunk)
                if progress_callback:
                    progress_callback(uploaded[0])
                yield chunk
        
        response = self.session.put(
            redirect_url,
            data=progress_generator(),
            headers={'Content-Type': 'application/octet-stream'}
        )
        response.raise_for_status()
        return True
    
    def append_file_streaming(self, hdfs_path: str,
                              data_generator: Generator[bytes, None, None],
                              progress_callback: Optional[Callable[[int], None]] = None) -> bool:
        """Append data to an existing HDFS file."""
        redirect_url = self._get_redirect_url('POST', hdfs_path, 'APPEND')
        
        uploaded = [0]
        
        def progress_generator():
            for chunk in data_generator:
                uploaded[0] += len(chunk)
                if progress_callback:
                    progress_callback(uploaded[0])
                yield chunk
        
        response = self.session.post(
            redirect_url,
            data=progress_generator(),
            headers={'Content-Type': 'application/octet-stream'}
        )
        response.raise_for_status()
        return True
    
    def make_dir(self, path: str) -> bool:
        """Create a directory in HDFS."""
        if not path.startswith('/'):
            path = '/' + path
        
        url = f"{self.base_url}{path}"
        params = {'op': 'MKDIRS', 'user.name': self.user}
        response = self.session.put(url, params=params)
        
        if response.status_code == 200:
            return response.json().get('boolean', False)
        response.raise_for_status()
        return False
    
    def exists(self, path: str) -> bool:
        """Check if a path exists in HDFS."""
        if not path.startswith('/'):
            path = '/' + path
        
        url = f"{self.base_url}{path}"
        params = {'op': 'GETFILESTATUS', 'user.name': self.user}
        response = self.session.get(url, params=params)
        return response.status_code == 200
    
    def get_file_status(self, path: str) -> Optional[Dict]:
        """Get file/directory status."""
        if not path.startswith('/'):
            path = '/' + path
        
        url = f"{self.base_url}{path}"
        params = {'op': 'GETFILESTATUS', 'user.name': self.user}
        response = self.session.get(url, params=params)
        
        if response.status_code == 200:
            return response.json().get('FileStatus')
        return None
    
    def list_dir(self, path: str = '/') -> List[Dict]:
        """List directory contents."""
        if not path.startswith('/'):
            path = '/' + path
        
        url = f"{self.base_url}{path}"
        params = {'op': 'LISTSTATUS', 'user.name': self.user}
        response = self.session.get(url, params=params)
        response.raise_for_status()
        
        return response.json().get('FileStatuses', {}).get('FileStatus', [])


# ============================================================
# Large File Upload Functions (streaming helpers)
# ============================================================

def get_client() -> StreamingWebHDFSClient:
    """Get configured HDFS client."""
    return StreamingWebHDFSClient(
        host=HDFS_HOST,
        port=WEBHDFS_PORT,
        user=HDFS_USER
    )


def file_chunk_generator(file_path: str, 
                         chunk_size: int = BUFFER_SIZE) -> Generator[bytes, None, None]:
    """Generate chunks from a local file."""
    with open(file_path, 'rb') as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            yield chunk


def upload_file(local_path: str, hdfs_path: str, 
                progress: Optional[UploadProgress] = None) -> bool:
    """
    Upload a single file to HDFS with streaming.
    """
    client = get_client()
    file_size = os.path.getsize(local_path)
    
    if progress:
        progress.start()
    
    def progress_callback(uploaded: int):
        if progress:
            progress.uploaded_bytes = uploaded
            # Print progress every 100MB
            if uploaded % (100 * 1024 * 1024) < BUFFER_SIZE:
                print(f"  {progress}")
    
    # Create parent directory
    parent_dir = str(Path(hdfs_path).parent)
    if parent_dir and parent_dir != '/':
        client.make_dir(parent_dir)
    
    # Stream file to HDFS
    generator = file_chunk_generator(local_path)
    client.create_file_streaming(
        hdfs_path, 
        generator, 
        file_size,
        progress_callback=progress_callback
    )
    
    return True


def upload_directory(local_dir: str, hdfs_dir: str, 
                     pattern: str = "*",
                     parallel: int = MAX_PARALLEL_UPLOADS) -> Dict[str, bool]:
    """
    Upload an entire directory to HDFS with parallel uploads.
    """
    local_path = Path(local_dir)
    files = list(local_path.glob(f"**/{pattern}"))
    files = [f for f in files if f.is_file()]
    
    if not files:
        print(f"No files found matching pattern '{pattern}' in {local_dir}")
        return {}
    
    # Calculate total size
    total_size = sum(f.stat().st_size for f in files)
    print(f"\n📁 Found {len(files)} files, total size: {total_size / (1024**3):.2f} GB")
    
    tracker = ProgressTracker()
    results = {}
    
    def upload_single(file_path: Path) -> tuple:
        rel_path = file_path.relative_to(local_path)
        hdfs_path = f"{hdfs_dir}/{rel_path}"
        
        progress = tracker.add_file(str(rel_path), file_path.stat().st_size)
        
        try:
            print(f"⬆️  Starting: {rel_path}")
            progress.start()
            success = upload_file(str(file_path), hdfs_path, progress)
            print(f"✓ Completed: {rel_path}")
            return (str(file_path), True)
        except Exception as e:
            print(f"✗ Failed: {rel_path} - {e}")
            return (str(file_path), False)
    
    # Upload files in parallel
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = {executor.submit(upload_single, f): f for f in files}
        
        for future in as_completed(futures):
            path, success = future.result()
            results[path] = success
            tracker.print_status()
    
    # Summary
    success_count = sum(1 for v in results.values() if v)
    print(f"\n{'='*60}")
    print(f"Upload Complete: {success_count}/{len(files)} files successful")
    print(f"{'='*60}")
    
    return results


def stream_from_url(url: str, hdfs_path: str, 
                    chunk_size: int = BUFFER_SIZE) -> bool:
    """
    Stream data from a URL directly to HDFS without local storage.
    (Left for generic URLs that do not need special auth)
    """
    client = get_client()
    
    print(f"📥 Streaming from: {url}")
    print(f"📤 To HDFS: {hdfs_path}")
    
    # Get content length if available
    head_response = requests.head(url, allow_redirects=True)
    total_size = int(head_response.headers.get('content-length', 0))
    
    if total_size:
        print(f"📊 Size: {total_size / (1024**3):.2f} GB")
    
    # Create parent directory
    parent_dir = str(Path(hdfs_path).parent)
    if parent_dir and parent_dir != '/':
        client.make_dir(parent_dir)
    
    # Stream from URL
    uploaded = [0]
    start_time = time.time()
    
    def url_generator():
        with requests.get(url, stream=True) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    uploaded[0] += len(chunk)
                    # Progress update every 100MB
                    if uploaded[0] % (100 * 1024 * 1024) < chunk_size:
                        elapsed = time.time() - start_time
                        speed = (uploaded[0] / (1024 * 1024)) / elapsed if elapsed > 0 else 0
                        if total_size:
                            pct = uploaded[0] / total_size * 100
                            print(f"  Progress: {pct:.1f}% @ {speed:.1f} MB/s")
                        else:
                            print(f"  Uploaded: {uploaded[0] / (1024**3):.2f} GB @ {speed:.1f} MB/s")
                    yield chunk
    
    client.create_file_streaming(hdfs_path, url_generator(), total_size)
    
    elapsed = time.time() - start_time
    speed = (uploaded[0] / (1024 * 1024)) / elapsed if elapsed > 0 else 0
    print(f"✓ Complete: {uploaded[0] / (1024**3):.2f} GB in {elapsed:.1f}s ({speed:.1f} MB/s)")
    
    return True


# ============================================================
# Archive extraction & streaming -> HDFS helpers
# ============================================================

def _stream_fileobj_to_hdfs(client, fileobj, hdfs_path: str, total_size: int = 0):
    """
    Upload a file-like object to HDFS by reading in BUFFER_SIZE chunks.
    fileobj should support .read(n) and return b'' at EOF.
    """
    parent_dir = str(Path(hdfs_path).parent)
    if parent_dir and parent_dir != '/':
        client.make_dir(parent_dir)

    def generator():
        while True:
            chunk = fileobj.read(BUFFER_SIZE)
            if not chunk:
                break
            yield chunk

    client.create_file_streaming(hdfs_path, generator(), total_size)


def extract_and_upload_tar(api_url: str, hdfs_dir: str) -> bool:
    """
    Stream-extract a tar/tar.gz/tgz archive and upload members to HDFS.
    This does NOT store the full archive locally.
    """
    client = get_client()

    with requests.get(api_url, stream=True) as resp:
        resp.raise_for_status()
        tf = tarfile.open(fileobj=resp.raw, mode='r|*')

        for member in tf:
            # Only regular files
            if not member.isreg():
                continue

            member_path = member.name
            hdfs_path = f"{hdfs_dir}/{member_path}"

            fileobj = tf.extractfile(member)
            if fileobj is None:
                print(f"⚠️  Skipping empty member: {member_path}")
                continue

            print(f"⬆️  Uploading: {member_path} -> {hdfs_path}")
            try:
                _stream_fileobj_to_hdfs(client, fileobj, hdfs_path, total_size=member.size)
                print(f"✓ Uploaded: {member_path}")
            except Exception as e:
                print(f"✗ Failed to upload {member_path}: {e}")
                return False

    return True


def extract_and_upload_zip(api_url: str, hdfs_dir: str) -> bool:
    """
    Download a ZIP to a temp file then extract members and upload to HDFS.
    Note: This writes the full ZIP to a temporary file.
    """
    client = get_client()

    tmp = tempfile.NamedTemporaryFile(delete=False)
    tmp_path = tmp.name
    try:
        print(f"📥 Downloading ZIP to temporary file: {tmp_path}")
        with requests.get(api_url, stream=True) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=BUFFER_SIZE):
                if chunk:
                    tmp.write(chunk)
        tmp.close()

        with zipfile.ZipFile(tmp_path, 'r') as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue

                member_path = info.filename
                hdfs_path = f"{hdfs_dir}/{member_path}"

                print(f"⬆️  Uploading: {member_path} -> {hdfs_path}")
                with zf.open(info) as member_f:
                    try:
                        _stream_fileobj_to_hdfs(client, member_f, hdfs_path, total_size=info.file_size)
                        print(f"✓ Uploaded: {member_path}")
                    except Exception as e:
                        print(f"✗ Failed to upload {member_path}: {e}")
                        return False

    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    return True


def extract_and_upload_archive(api_url: str, hdfs_dir: str) -> bool:
    """
    Detect archive type by URL suffix or Content-Type and extract accordingly.
    Supported: .tar, .tar.gz, .tgz, .zip
    """
    lower = api_url.lower()
    if lower.endswith('.tar.gz') or lower.endswith('.tgz') or lower.endswith('.tar'):
        return extract_and_upload_tar(api_url, hdfs_dir)
    if lower.endswith('.zip'):
        return extract_and_upload_zip(api_url, hdfs_dir)

    # If extension unknown, try to sniff Content-Type
    try:
        head = requests.head(api_url, allow_redirects=True)
        ctype = head.headers.get('content-type', '').lower()
        if 'zip' in ctype:
            return extract_and_upload_zip(api_url, hdfs_dir)
        if 'tar' in ctype or 'gzip' in ctype:
            return extract_and_upload_tar(api_url, hdfs_dir)
    except Exception:
        pass

    raise ValueError("Unsupported or unknown archive type. Please provide a .tar/.tar.gz/.tgz or .zip URL.")


def ingest_1tb_dataset(api_url: str, hdfs_path: str, chunk_size: int = BUFFER_SIZE) -> bool:
    """
    Legacy function kept for generic URL -> HDFS streaming (uploads the archive).
    """
    try:
        return stream_from_url(api_url, hdfs_path, chunk_size)
    except Exception as e:
        print(f"✗ Ingestion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


# ============================================================
# Kaggle-specific helper: download via kaggle CLI, unzip & stream to HDFS
# ============================================================

def ingest_kaggle_zip_unpacked(dataset: str, hdfs_dir: str) -> bool:
    """
    Download Kaggle dataset ZIP using kaggle CLI, unzip on-the-fly,
    and stream files directly into HDFS (so HDFS contains the extracted files).

    `dataset` example: 'awsaf49/artifact-dataset'
    """
    client = get_client()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Use kaggle CLI to download dataset into tmpdir
        print(f"📥 Downloading Kaggle dataset: {dataset} -> {tmpdir}")
        try:
            subprocess.run(
            ["kaggle", "datasets", "download", dataset, "-p", tmpdir],
            check=True
        )
        except subprocess.CalledProcessError as e:
            print("✗ Kaggle download failed. Make sure kaggle CLI is installed and ~/.kaggle/kaggle.json is present.")
            raise

        # Find downloaded zip (kaggle names it like <dataset>.zip)
        zip_files = [f for f in os.listdir(tmpdir) if f.lower().endswith(".zip")]
        if not zip_files:
            raise RuntimeError("ZIP not found after Kaggle download. Check the dataset id or kaggle CLI output.")
        zip_path = os.path.join(tmpdir, zip_files[0])

        print(f"📦 Streaming unzip -> HDFS dir: {hdfs_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue

                member_path = info.filename
                hdfs_path = f"{hdfs_dir}/{member_path}"
                parent_dir = str(Path(hdfs_path).parent)
                if parent_dir and parent_dir != '/':
                    client.make_dir(parent_dir)

                print(f"⬆️  Uploading: {member_path} -> {hdfs_path} ({info.file_size} bytes)")
                with zf.open(info) as f:
                    def gen():
                        while True:
                            chunk = f.read(BUFFER_SIZE)
                            if not chunk:
                                break
                            yield chunk

                    client.create_file_streaming(
                        hdfs_path,
                        gen(),
                        total_size=info.file_size
                    )

        print("✅ Kaggle dataset fully ingested & unpacked into HDFS")
        return True


# ============================================================
# Example Usage (main)
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Enhanced WebHDFS Client for Large Data Uploads (Unpacked ingestion)")
    print("=" * 60)
    
    client = get_client()
    
    # Test connection
    print("\n1. Testing HDFS connection...")
    try:
        files = client.list_dir('/')
        print(f"✓ Connected to HDFS")
    except Exception as e:
        print(f"✗ Connection failed: {e}")
        exit(1)
    
    # Example: Ingest Kaggle dataset and unpack directly into HDFS
    print("\n2. Ingesting Kaggle dataset (unpacked) into HDFS...")
    # <-- small line change from your original script:
    # replaced `stream_from_url(kaggle_url, hdfs_path)` with:
    ingest_kaggle_zip_unpacked(
        dataset="xhlulu/140k-real-and-fake-faces",
        hdfs_dir="/user/root/data/custom-dataset"
    )
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)
