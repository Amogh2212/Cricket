"""
ctx.py — CLI tool for updating the project context graph.

Usage:
    python ctx.py goal "Build a cricket shot classifier"
    python ctx.py task "Created login API"
    python ctx.py file "pose_live.py" "Live skeleton overlay"
    python ctx.py bug "Password mismatch issue"
    python ctx.py decision "Use LSTM over Transformer"
    python ctx.py next "Fix hashing logic"
    python ctx.py summary                          # print current context
    python ctx.py handoff                          # generate HANDOFF.md
    python ctx.py reset                            # wipe context (asks confirmation)
"""

import sys
import os

# Ensure imports work regardless of where the script is called from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from context_logger import log_update, get_summary, export_handoff, reset_context


USAGE = """
Usage: python ctx.py <command> [args...]

Commands:
  goal     "..."                Set the project goal
  task     "..."                Log a completed task
  file     "name" "description" Track a file with description
  bug      "..."                Log a known bug
  decision "..."                Log a design decision
  next     "..."                Set the next step

  summary                      Print current context summary
  handoff                      Generate HANDOFF.md for agent switch
  reset                        Reset context to empty state
""".strip()


def main():
    if len(sys.argv) < 2:
        print(USAGE)
        sys.exit(1)

    command = sys.argv[1].lower().strip()

    # ── Special commands (no content argument) ────────────────────────────────
    if command == "summary":
        print(get_summary())
        return

    if command == "handoff":
        md = export_handoff()
        print(md)
        print("[OK] Saved to HANDOFF.md")
        return

    if command == "reset":
        confirm = input("Reset all context? This cannot be undone. (y/N): ").strip().lower()
        if confirm == "y":
            reset_context()
            print("[OK] Context reset.")
        else:
            print("Cancelled.")
        return

    # ── Update commands ───────────────────────────────────────────────────────
    if command == "file":
        # Requires two arguments: filename and description
        if len(sys.argv) < 4:
            print("Error: 'file' requires two arguments: filename and description")
            print('  Example: python ctx.py file "pose_live.py" "Live skeleton overlay"')
            sys.exit(1)
        filename = sys.argv[2]
        description = sys.argv[3]
        log_update("file", [filename, description])
        print(f"[OK] File tracked: {filename} — {description}")
        return

    # All other commands take a single content argument
    if len(sys.argv) < 3:
        print(f"Error: '{command}' requires a content argument.")
        print(f'  Example: python ctx.py {command} "your message here"')
        sys.exit(1)

    content = sys.argv[2]
    valid_commands = {"goal", "task", "bug", "decision", "next"}

    if command not in valid_commands:
        print(f"Error: Unknown command '{command}'.")
        print(USAGE)
        sys.exit(1)

    log_update(command, content)

    # Friendly confirmation
    labels = {
        "goal": "Goal set",
        "task": "Task logged",
        "bug": "Bug logged",
        "decision": "Decision logged",
        "next": "Next step set",
    }
    print(f"[OK] {labels[command]}: {content}")


if __name__ == "__main__":
    main()
