import argparse
from pathlib import Path

from db import ClipDB
from engine import ClipEngine

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi"}


def index_path(target: str, fps: float, batch_size: int, db_path: str):
    """Recursively indexes all supported video files in a directory or single file."""
    path = Path(target)
    if not path.exists():
        print(f"Error: path not found: {target}")
        return

    if path.is_file():
        video_files = [path]
    else:
        video_files = [
            p for p in path.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS
        ]

    if not video_files:
        print(f"No video files found in {target}")
        return

    db = ClipDB(db_path=db_path)

    # Filter out already indexed clips before loading the model onto GPU
    pending = [v for v in video_files if not db.is_indexed(str(v.resolve()))]
    skipped = len(video_files) - len(pending)

    if skipped:
        print(f"Skipping {skipped} already indexed clip(s).")
    if not pending:
        print("Everything is already indexed.")
        return

    engine = ClipEngine()

    for idx, video_file in enumerate(pending, start=1):
        video_str = str(video_file.resolve())
        print(f"[{idx}/{len(pending)}] Indexing: {video_file.name}")

        frames = engine.extract_frames(video_str, target_fps=fps)
        if not frames:
            print(f"  Warning: no frames extracted from {video_file.name}, skipping.")
            continue

        timestamps = [f["timestamp"] for f in frames]
        embeddings = engine.embed_frames(frames, batch_size=batch_size)
        db.add_video(video_str, timestamps, embeddings)

    print("Indexing complete.")


def format_timestamp(seconds: float) -> str:
    """Formats seconds into MM:SS."""
    mins, secs = divmod(int(seconds), 60)
    return f"{mins:02d}:{secs:02d}"


def run_search(query: str | None, top_k: int, db_path: str):
    """Runs a single search query or starts an interactive search loop."""
    db = ClipDB(db_path=db_path)
    engine = ClipEngine()

    def execute_query(q: str):
        text_emb = engine.embed_text(q)
        results = db.search(text_emb, top_k=top_k)

        if not results:
            print("No results found. Make sure you have indexed clips first.")
            return

        print(f"\nTop {len(results)} matches for '{q}':")
        for rank, hit in enumerate(results, start=1):
            filename = Path(hit["video_path"]).name
            ts = format_timestamp(hit["timestamp_s"])
            print(f"  {rank}. [{ts}] {filename} (score: {hit['score']})")
        print()

    if query:
        execute_query(query)
        return

    # Interactive mode avoids reloading the model between queries
    print("Interactive search mode. Type 'q' to exit.")
    while True:
        q = input("Search: ").strip()
        if not q or q.lower() in {"q", "quit", "exit"}:
            break
        execute_query(q)


def main():
    parser = argparse.ArgumentParser(
        prog="clipgrep",
        description="Local natural language search engine for gaming clips.",
    )
    parser.add_argument(
        "--db", default="./data", help="Path to the ChromaDB storage directory"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Index subcommand
    index_parser = subparsers.add_parser("index", help="Index a video file or folder")
    index_parser.add_argument("path", help="Path to a video file or directory")
    index_parser.add_argument(
        "-f", "--fps", type=float, default=1.0, help="Frames per second to sample"
    )
    index_parser.add_argument(
        "-b", "--batch_size", type=int, default=16, help="GPU inference batch size"
    )

    # Search subcommand
    search_parser = subparsers.add_parser("search", help="Search indexed clips")
    search_parser.add_argument(
        "query", nargs="?", default=None, help="Search query (omit for interactive mode)"
    )
    search_parser.add_argument(
        "-k", "--top_k", type=int, default=5, help="Number of results to return"
    )

    args = parser.parse_args()

    if args.command == "index":
        index_path(args.path, args.fps, args.batch_size, args.db)
    elif args.command == "search":
        run_search(args.query, args.top_k, args.db)


if __name__ == "__main__":
    main()