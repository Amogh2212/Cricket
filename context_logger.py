"""
context_logger.py — Lightweight persistent context tracking for AI agent handoffs.

Maintains a context_graph.json file that any AI agent (Codex, Cursor, Antigravity)
can read to instantly understand project state without re-discovery.

Usage:
    from context_logger import log_update, get_context, get_summary, export_handoff

    log_update("goal", "Build a cricket shot classifier")
    log_update("task", "Created webcam pipeline")
    log_update("file", ["pose_live.py", "Live skeleton overlay"])
    log_update("bug", "Camera index fails on USB webcam")
    log_update("decision", "Use Task API instead of Solutions API")
    log_update("next", "Record batting videos for dataset")
"""

import json
import os
from datetime import datetime

# ── Path to the context graph file (same directory as this module) ────────────
CONTEXT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "context_graph.json")

# ── Default empty structure ───────────────────────────────────────────────────
_DEFAULT_CONTEXT = {
    "goal": "",
    "tasks": [],
    "files": {},
    "bugs": [],
    "decisions": [],
    "next_step": "",
    "last_updated": "",
}


def _load() -> dict:
    """Load context_graph.json safely. Returns default if missing or corrupt."""
    if not os.path.exists(CONTEXT_FILE):
        return dict(_DEFAULT_CONTEXT)
    try:
        with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Ensure all expected keys exist (handles partial/old files)
        for key, default in _DEFAULT_CONTEXT.items():
            if key not in data:
                data[key] = type(default)() if isinstance(default, (list, dict)) else default
        return data
    except (json.JSONDecodeError, IOError, ValueError):
        # Corrupt file — back it up and start fresh
        backup = CONTEXT_FILE + ".bak"
        try:
            os.replace(CONTEXT_FILE, backup)
        except OSError:
            pass
        return dict(_DEFAULT_CONTEXT)


def _save(data: dict) -> None:
    """Write context_graph.json atomically (write-then-rename)."""
    data["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = CONTEXT_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, CONTEXT_FILE)


# ── Public API ────────────────────────────────────────────────────────────────

def log_update(update_type: str, content) -> None:
    """
    Log an update to the context graph.

    Args:
        update_type: One of "goal", "task", "file", "bug", "decision", "next".
        content:     String for most types.
                     For "file": a list/tuple of [filename, description].

    Examples:
        log_update("goal", "Build real-time cricket shot classifier")
        log_update("task", "Set up MediaPipe pose detection")
        log_update("file", ["pose_live.py", "Live webcam skeleton overlay"])
        log_update("bug", "Low FPS on integrated GPU")
        log_update("decision", "Use pose_landmarker_heavy for best accuracy")
        log_update("next", "Record batting videos")
    """
    data = _load()
    update_type = update_type.lower().strip()

    if update_type == "goal":
        data["goal"] = str(content)

    elif update_type == "task":
        task_str = str(content)
        if task_str not in data["tasks"]:  # prevent duplicates
            data["tasks"].append(task_str)

    elif update_type == "file":
        # content should be [filename, description]
        if isinstance(content, (list, tuple)) and len(content) >= 2:
            filename, description = str(content[0]), str(content[1])
        else:
            # Fallback: treat as filename with empty description
            filename, description = str(content), ""
        data["files"][filename] = description

    elif update_type == "bug":
        bug_str = str(content)
        if bug_str not in data["bugs"]:
            data["bugs"].append(bug_str)

    elif update_type == "decision":
        dec_str = str(content)
        if dec_str not in data["decisions"]:
            data["decisions"].append(dec_str)

    elif update_type == "next":
        data["next_step"] = str(content)

    else:
        raise ValueError(
            f"Unknown update_type '{update_type}'. "
            f"Use: goal, task, file, bug, decision, next."
        )

    _save(data)


def get_context() -> dict:
    """Return the full context graph as a dictionary."""
    return _load()


def get_summary() -> str:
    """Return a clean, readable summary string suitable for pasting into an AI agent."""
    data = _load()
    lines = []
    lines.append("=" * 50)
    lines.append("  PROJECT CONTEXT SUMMARY")
    lines.append("=" * 50)

    lines.append(f"\nGoal: {data['goal'] or '(not set)'}")

    if data["tasks"]:
        lines.append(f"\nCompleted Tasks ({len(data['tasks'])}):")
        for i, task in enumerate(data["tasks"], 1):
            lines.append(f"  {i}. {task}")

    if data["files"]:
        lines.append(f"\nTracked Files ({len(data['files'])}):")
        for fname, desc in data["files"].items():
            lines.append(f"  - {fname}: {desc}" if desc else f"  - {fname}")

    if data["bugs"]:
        lines.append(f"\nKnown Bugs ({len(data['bugs'])}):")
        for bug in data["bugs"]:
            lines.append(f"  [!] {bug}")

    if data["decisions"]:
        lines.append(f"\nDecisions ({len(data['decisions'])}):")
        for dec in data["decisions"]:
            lines.append(f"  > {dec}")

    lines.append(f"\nNext Step: {data['next_step'] or '(not set)'}")
    lines.append(f"Last Updated: {data['last_updated'] or 'never'}")
    lines.append("=" * 50)
    return "\n".join(lines)


def export_handoff() -> str:
    """
    Generate a markdown-formatted handoff summary for switching AI agents.
    Also saves it to HANDOFF.md in the project directory.
    """
    data = _load()

    tasks_md = "\n".join(f"- [x] {t}" for t in data["tasks"]) if data["tasks"] else "- (none yet)"
    bugs_md = "\n".join(f"- [!] {b}" for b in data["bugs"]) if data["bugs"] else "- (none)"
    files_md = "\n".join(
        f"- `{f}`: {d}" if d else f"- `{f}`" for f, d in data["files"].items()
    ) if data["files"] else "- (none tracked)"
    decisions_md = "\n".join(f"- {d}" for d in data["decisions"]) if data["decisions"] else "- (none)"

    md = f"""# AGENT HANDOFF

> Auto-generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
> Paste this into any AI agent to resume work instantly.

## Goal
{data['goal'] or '(not set)'}

## Completed Tasks
{tasks_md}

## Known Bugs
{bugs_md}

## Tracked Files
{files_md}

## Key Decisions
{decisions_md}

## Next Step
**{data['next_step'] or '(not set)'}**
"""

    # Save to HANDOFF.md alongside this module
    handoff_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HANDOFF.md")
    with open(handoff_path, "w", encoding="utf-8") as f:
        f.write(md)

    return md


def reset_context() -> None:
    """Reset the context graph to its empty default state."""
    _save(dict(_DEFAULT_CONTEXT))


# ── Quick self-test when run directly ─────────────────────────────────────────
if __name__ == "__main__":
    print("Running context_logger self-test...\n")

    reset_context()

    log_update("goal", "Build real-time cricket shot classifier")
    log_update("task", "Set up Python venv and installed dependencies")
    log_update("task", "Built live webcam pose detection pipeline")
    log_update("file", ["pose_live.py", "Live skeleton overlay with FPS counter"])
    log_update("file", ["pose_keypoints.py", "Extract 132-value keypoint array"])
    log_update("bug", "Camera index 0 fails on some USB webcams")
    log_update("decision", "Use MediaPipe Task API instead of deprecated Solutions API")
    log_update("next", "Record batting videos for 8 shot types")

    # Duplicate — should NOT appear twice
    log_update("task", "Built live webcam pose detection pipeline")
    log_update("bug", "Camera index 0 fails on some USB webcams")

    print(get_summary())
    print("\n--- Handoff Markdown ---\n")
    print(export_handoff())
    print("Self-test complete. Check context_graph.json and HANDOFF.md")
