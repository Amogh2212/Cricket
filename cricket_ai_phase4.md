# Cricket AI — Phase 4: AI Bowler, Field Setter & Scoring Engine

> **Goal:** Build the complete game logic layer — an AI bowler that decides deliveries, a dynamic field setter that adapts to your weaknesses, and a scoring engine that converts shot + delivery + field into runs or wickets. End result: a fully playable terminal cricket game driven by your real webcam.  
> **Duration:** 2–3 weeks  
> **Difficulty:** Intermediate  
> **Prerequisite:** Phase 3 complete — `models/shot_classifier.pt` saved, live inference working, shot label appears on screen in real time.

---

## Table of Contents

1. [What You Will Build](#1-what-you-will-build)
2. [System Design — How the Pieces Fit Together](#2-system-design--how-the-pieces-fit-together)
3. [Core Concepts — Deliveries, Fields, and Scoring](#3-core-concepts--deliveries-fields-and-scoring)
4. [Updated Project Folder Structure](#4-updated-project-folder-structure)
5. [Step 1 — Install Phase 4 Dependencies](#5-step-1--install-phase-4-dependencies)
6. [Step 2 — Define Game Entities](#6-step-2--define-game-entities)
7. [Step 3 — Build the Delivery System](#7-step-3--build-the-delivery-system)
8. [Step 4 — Build the Field Setter](#8-step-4--build-the-field-setter)
9. [Step 5 — Build the Scoring Matrix](#9-step-5--build-the-scoring-matrix)
10. [Step 6 — Build the Rule-Based AI Bowler](#10-step-6--build-the-rule-based-ai-bowler)
11. [Step 7 — Build the Game State Manager](#11-step-7--build-the-game-state-manager)
12. [Step 8 — Build the Ball-by-Ball Logger](#12-step-8--build-the-ball-by-ball-logger)
13. [Step 9 — Wire Everything Into the Game Loop](#13-step-9--wire-everything-into-the-game-loop)
14. [Step 10 — Visualise the Pitch Map and Field](#14-step-10--visualise-the-pitch-map-and-field)
15. [Step 11 — Full Playable Game Runner](#15-step-11--full-playable-game-runner)
16. [Scoring Logic Deep Dive](#16-scoring-logic-deep-dive)
17. [Troubleshooting](#17-troubleshooting)
18. [Phase 4 Checklist](#18-phase-4-checklist)
19. [What Comes Next — Phase 5 Preview](#19-what-comes-next--phase-5-preview)

---

## 1. What You Will Build

By the end of Phase 4 you will have a **fully playable real-time cricket game** with:

- An **AI bowler** that selects delivery type (line, length, pace, swing, spin) based on your batting weaknesses and match situation
- A **field setter** that places 10 fielders dynamically based on your shot history
- A **scoring engine** that uses a probabilistic matrix to decide runs (0, 1, 2, 3, 4, 6) or wicket (W) from the combination of shot played + delivery bowled + field position
- A **game state manager** tracking score, wickets, overs, balls, run rate, and required rate
- A **ball-by-ball SQLite logger** storing every delivery permanently for post-match analysis
- A **pitch map visualiser** showing where each shot went on the field in real time
- A **terminal game loop** that drives the whole experience — webcam reads your shot, AI responds, score updates

This is the phase where the project transforms from a "computer vision experiment" into an actual interactive game.

---

## 2. System Design — How the Pieces Fit Together

Understanding the data flow before writing code prevents architectural mistakes that are painful to undo later.

```
┌─────────────────────────────────────────────────────────────────┐
│                         GAME LOOP (one ball)                    │
└─────────────────────────────────────────────────────────────────┘

   1. AI Bowler Brain
      ├── Reads: player_stats, match_situation, allowed_fields
      ├── Decides: delivery_type (line + length + pace + spin)
      └── Outputs: Delivery object

   2. Field Setter
      ├── Reads: player_stats, delivery_type
      ├── Places: 10 FieldPosition objects on a 360° pitch map
      └── Outputs: Field object (list of FieldPosition)

   3. Camera + Shot Classifier (Phase 3)
      ├── Records: 30 frames of webcam footage
      ├── Runs: LSTM model inference
      └── Outputs: ShotResult (label, confidence, direction, elevation)

   4. Scoring Engine
      ├── Reads: ShotResult + Delivery + Field
      ├── Looks up: probability tables for each combination
      └── Outputs: BallOutcome (runs=4, or wicket=True, extras, etc.)

   5. Game State Manager
      ├── Updates: score, wickets, overs, ball count
      ├── Checks: match end conditions
      └── Outputs: updated GameState

   6. Logger
      └── Writes: full ball record to SQLite database

   7. Pitch Map Visualiser
      └── Draws: shot direction on field diagram (OpenCV overlay)

   LOOP BACK TO 1 unless match is over
```

Every component is a separate Python class in its own file. They communicate through well-defined data objects (Python dataclasses). This means you can swap out the AI bowler logic (e.g. upgrade to RL in Phase 6) without touching the scoring engine.

---

## 3. Core Concepts — Deliveries, Fields, and Scoring

### Delivery dimensions

Every ball bowled has four independent dimensions:

| Dimension | Options | Effect on play |
|---|---|---|
| **Line** | Off stump, Middle, Leg stump, Outside off, Wide | Determines which shots are natural |
| **Length** | Yorker, Full, Good length, Short of good, Short (bouncer) | Determines footwork needed |
| **Pace** | Slow (< 110 km/h), Medium (110–125), Fast (> 125) | Changes reaction time |
| **Swing/Spin** | None, Inswing, Outswing, Off-spin, Leg-spin | Changes ball movement |

A delivery is the **combination** of all four:  
`Good length + Off stump + Fast + Outswing` = classic seam bowling challenge  
`Yorker + Middle + Fast + Inswing` = hardest delivery to score from

### Field positions

A cricket field has named positions on a 360° circle around the batsman. Each fielder stands at a specific angle (0°–360°) and distance from the wicket.

```
                    straight (0°)
                        │
       fine leg (330°)  │  third man (30°)
                  \     │     /
    square leg (270°)───┼───(90°) point
                  /     │     \
     mid-wicket (225°)  │  cover (135°)
                        │
                   mid-on (200°)  mid-off (160°)
```

The scoring engine checks whether a fielder is positioned in the zone the shot travels through. If yes, runs are cut off. If no fielder, runs are scored freely.

### The scoring probability model

For each combination of shot and delivery, you define a **probability distribution** over outcomes:

```python
# Example: cover_drive vs good_length_off_stump_fast_outswing
outcome_probs = {
    "6":      0.02,
    "4":      0.25,
    "3":      0.03,
    "2":      0.08,
    "1":      0.20,
    "0":      0.22,    # dot ball
    "wicket": 0.20,    # edge to slip or keeper
}
```

The field then **modifies** these probabilities:
- Fielder in the cover region → 4s become 1s or 0s
- No fielder at fine leg → leg-side shots score freely

This produces realistic, variable outcomes that feel like real cricket — the same shot doesn't always give the same result.

---

## 4. Updated Project Folder Structure

```
cricket-ai/
│
├── phase1_pose/                     ← Phase 1 (complete)
├── phase2_data/                     ← Phase 2 (complete)
├── phase3_model/                    ← Phase 3 (complete)
│
├── phase4_game/                     ← NEW — Phase 4 game engine
│   ├── __init__.py
│   ├── entities.py                  ← Step 2: dataclasses (Delivery, Shot, Field …)
│   ├── delivery.py                  ← Step 3: DeliverySystem
│   ├── field.py                     ← Step 4: FieldSetter
│   ├── scoring.py                   ← Step 5: ScoringMatrix + ScoringEngine
│   ├── bowler.py                    ← Step 6: AIBowler (rule-based)
│   ├── game_state.py                ← Step 7: GameState + GameStateManager
│   ├── logger.py                    ← Step 8: BallLogger (SQLite)
│   ├── pitch_map.py                 ← Step 10: PitchMapVisualiser (OpenCV)
│   └── game_runner.py               ← Step 11: full game loop
│
├── data/
│   ├── game_logs/                   ← NEW — SQLite match databases
│   │   └── match_YYYYMMDD_HHMMSS.db
│   └── field_presets/               ← NEW — JSON field configurations
│       ├── attacking.json
│       ├── defensive.json
│       └── yorker_trap.json
│
├── models/                          ← Phase 3 (complete)
├── outputs/                         ← Phase 3 plots
├── requirements.txt
└── README.md
```

Create new directories:

```bash
mkdir phase4_game data/game_logs data/field_presets
touch phase4_game/__init__.py
```

---

## 5. Step 1 — Install Phase 4 Dependencies

All Phase 4 dependencies are from the standard library or already installed. Confirm:

```bash
python -c "import sqlite3; print('sqlite3 OK')"
python -c "import json; print('json OK')"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
```

Install any missing extras:

```bash
pip install tabulate          # pretty terminal tables
pip install colorama          # terminal colour output
pip freeze > requirements.txt
```

---

## 6. Step 2 — Define Game Entities

All data flowing between components uses Python dataclasses — typed, self-documenting containers with no hidden logic. Define them all in one place.

Create `phase4_game/entities.py`:

```python
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from enum import Enum


# ══════════════════════════════════════════════════════════════════════════════
#  DELIVERY ENUMS
# ══════════════════════════════════════════════════════════════════════════════

class Line(Enum):
    WIDE_OUTSIDE_OFF = "wide_outside_off"
    OUTSIDE_OFF      = "outside_off"
    OFF_STUMP        = "off_stump"
    MIDDLE           = "middle"
    LEG_STUMP        = "leg_stump"
    OUTSIDE_LEG      = "outside_leg"


class Length(Enum):
    YORKER          = "yorker"           # full, into the block hole
    FULL_TOSS       = "full_toss"        # above waist height before bounce
    FULL            = "full"             # drives encouraged
    GOOD_LENGTH     = "good_length"      # neither drive nor pull — awkward
    SHORT_OF_GOOD   = "short_of_good"    # pulling possible
    SHORT           = "short"            # clear bouncer


class Pace(Enum):
    SLOW   = "slow"     # < 110 km/h  (spinners, slow-medium)
    MEDIUM = "medium"   # 110–125 km/h
    FAST   = "fast"     # > 125 km/h


class SwingSpin(Enum):
    NONE      = "none"
    INSWING   = "inswing"
    OUTSWING  = "outswing"
    OFF_SPIN  = "off_spin"
    LEG_SPIN  = "leg_spin"
    GOOGLY    = "googly"


class BowlerType(Enum):
    FAST_BOWLER   = "fast_bowler"
    SEAM_BOWLER   = "seam_bowler"
    OFF_SPINNER   = "off_spinner"
    LEG_SPINNER   = "leg_spinner"


# ══════════════════════════════════════════════════════════════════════════════
#  SHOT ENUMS & DIRECTION
# ══════════════════════════════════════════════════════════════════════════════

class ShotType(Enum):
    COVER_DRIVE    = "cover_drive"
    PULL_SHOT      = "pull_shot"
    STRAIGHT_DRIVE = "straight_drive"
    SWEEP          = "sweep"
    CUT_SHOT       = "cut_shot"
    FLICK          = "flick"
    DEFEND         = "defend"
    LEAVE          = "leave"
    UNCERTAIN      = "uncertain"    # low-confidence prediction


class ShotDirection(Enum):
    """
    Broad zones on the field, measured in degrees from straight (0°).
    Right-handed batsman convention.
    """
    STRAIGHT        = 0     # straight down the ground
    THIRD_MAN       = 30    # edge / glance to third man
    POINT           = 90    # cut or square drive
    COVER           = 135   # cover drive zone
    MID_OFF         = 160   # mid-off drive
    MID_ON          = 200   # mid-on push
    MID_WICKET      = 225   # flick / pull
    SQUARE_LEG      = 270   # square pull / sweep
    FINE_LEG        = 330   # glance / deflection


# ══════════════════════════════════════════════════════════════════════════════
#  FIELD POSITION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class FieldPosition:
    """
    One fielder on the field.
    angle_deg: 0 = straight, clockwise for right-hand batter
    radius:    0.0 (at crease) to 1.0 (boundary)
    """
    name:      str
    angle_deg: float     # 0–360
    radius:    float     # 0.0–1.0 (1.0 = boundary)
    catching:  bool = False    # True = slip cordon / catching position

    def to_dict(self) -> dict:
        return {
            "name":      self.name,
            "angle_deg": self.angle_deg,
            "radius":    self.radius,
            "catching":  self.catching,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FieldPosition":
        return cls(**d)


@dataclass
class Field:
    """The full 10-fielder field placement (excludes bowler and keeper)."""
    positions: List[FieldPosition] = field(default_factory=list)
    preset_name: str = "custom"

    def get_fielder_at_angle(self,
                              target_angle: float,
                              tolerance_deg: float = 25.0) -> Optional[FieldPosition]:
        """
        Return the fielder closest to target_angle if within tolerance.
        Used by scoring engine to check if a shot is fielded.
        """
        for fp in self.positions:
            diff = abs(fp.angle_deg - target_angle) % 360
            diff = min(diff, 360 - diff)   # handle wrap-around
            if diff <= tolerance_deg:
                return fp
        return None

    def to_dict(self) -> dict:
        return {
            "preset_name": self.preset_name,
            "positions":   [p.to_dict() for p in self.positions]
        }


# ══════════════════════════════════════════════════════════════════════════════
#  DELIVERY
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Delivery:
    """One ball bowled by the AI."""
    line:      Line
    length:    Length
    pace:      Pace
    swing_spin: SwingSpin
    bowler_type: BowlerType

    # Narrative description for display
    @property
    def description(self) -> str:
        parts = [
            self.pace.value,
            self.swing_spin.value if self.swing_spin != SwingSpin.NONE else "",
            self.length.value,
            "on",
            self.line.value,
        ]
        return " ".join(p for p in parts if p).replace("_", " ")

    def to_dict(self) -> dict:
        return {
            "line":        self.line.value,
            "length":      self.length.value,
            "pace":        self.pace.value,
            "swing_spin":  self.swing_spin.value,
            "bowler_type": self.bowler_type.value,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SHOT RESULT (from Phase 3 model)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ShotResult:
    """Output of the Phase 3 shot classifier for one ball."""
    shot_type:       ShotType
    confidence:      float                 # 0.0–1.0
    direction_deg:   float                 # estimated shot direction in degrees
    all_probs:       Dict[str, float]      # full probability distribution
    frame_count:     int = 30              # frames used for prediction

    @property
    def is_confident(self) -> bool:
        return self.confidence >= 0.60

    def to_dict(self) -> dict:
        return {
            "shot_type":     self.shot_type.value,
            "confidence":    round(self.confidence, 4),
            "direction_deg": round(self.direction_deg, 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  BALL OUTCOME
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BallOutcome:
    """The result of one completed ball."""
    runs:         int            # 0, 1, 2, 3, 4, or 6
    is_wicket:    bool           # True = batter dismissed
    is_dot:       bool           # True = 0 runs (no wicket)
    is_boundary:  bool           # True = 4 or 6
    is_six:       bool           # True = 6
    extras:       int = 0        # wide, no-ball, bye, leg-bye
    extra_type:   str = ""       # "wide" | "no_ball" | "bye" | "leg_bye" | ""
    wicket_type:  str = ""       # "caught" | "bowled" | "lbw" | "run_out" | ""
    commentary:   str = ""       # human-readable ball description

    def to_dict(self) -> dict:
        return {
            "runs":        self.runs,
            "is_wicket":   self.is_wicket,
            "is_boundary": self.is_boundary,
            "is_six":      self.is_six,
            "extras":      self.extras,
            "extra_type":  self.extra_type,
            "wicket_type": self.wicket_type,
            "commentary":  self.commentary,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  PLAYER STATS  (maintained throughout the match for AI decisions)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PlayerStats:
    """Rolling statistics on the human player's batting."""
    balls_faced:      int = 0
    runs_scored:      int = 0
    wickets_lost:     int = 0
    dot_balls:        int = 0
    boundaries:       int = 0
    sixes:            int = 0

    # Per-shot-type counts
    shot_counts:      Dict[str, int]  = field(default_factory=dict)
    shot_runs:        Dict[str, int]  = field(default_factory=dict)
    shot_wickets:     Dict[str, int]  = field(default_factory=dict)

    # Per-delivery-zone counts
    weakness_zones:   Dict[str, int]  = field(default_factory=dict)

    def update(self, shot: ShotResult, outcome: BallOutcome):
        """Update stats after each ball."""
        self.balls_faced += 1
        self.runs_scored += outcome.runs

        if outcome.is_dot:
            self.dot_balls += 1
        if outcome.is_boundary:
            self.boundaries += 1
        if outcome.is_six:
            self.sixes += 1
        if outcome.is_wicket:
            self.wickets_lost += 1

        label = shot.shot_type.value
        self.shot_counts[label]  = self.shot_counts.get(label, 0) + 1
        self.shot_runs[label]    = self.shot_runs.get(label, 0) + outcome.runs
        self.shot_wickets[label] = self.shot_wickets.get(label, 0) + (1 if outcome.is_wicket else 0)

    @property
    def strike_rate(self) -> float:
        if self.balls_faced == 0:
            return 0.0
        return (self.runs_scored / self.balls_faced) * 100

    @property
    def dot_ball_percentage(self) -> float:
        if self.balls_faced == 0:
            return 0.0
        return (self.dot_balls / self.balls_faced) * 100

    def most_dangerous_shot(self) -> Optional[str]:
        """Shot type with the highest average runs per ball."""
        if not self.shot_counts:
            return None
        avgs = {
            s: self.shot_runs.get(s, 0) / max(self.shot_counts[s], 1)
            for s in self.shot_counts
        }
        return max(avgs, key=avgs.get)

    def weakest_shot(self) -> Optional[str]:
        """Shot type with the most wickets per ball played."""
        if not self.shot_counts:
            return None
        rates = {
            s: self.shot_wickets.get(s, 0) / max(self.shot_counts[s], 1)
            for s in self.shot_counts
        }
        return max(rates, key=rates.get)
```

---

## 7. Step 3 — Build the Delivery System

The delivery system defines all valid deliveries and provides methods to construct specific ones by name.

Create `phase4_game/delivery.py`:

```python
import random
from phase4_game.entities import (
    Delivery, Line, Length, Pace, SwingSpin, BowlerType
)


# ── Pre-defined delivery templates ────────────────────────────────────────────
# Named deliveries for easy reference by the AI Bowler and field setter.

DELIVERY_TEMPLATES: dict[str, dict] = {
    # Fast bowler stock deliveries
    "good_length_off":      {"line": Line.OFF_STUMP,    "length": Length.GOOD_LENGTH,   "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "good_length_middle":   {"line": Line.MIDDLE,       "length": Length.GOOD_LENGTH,   "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "yorker_inswing":       {"line": Line.LEG_STUMP,    "length": Length.YORKER,        "pace": Pace.FAST,   "swing_spin": SwingSpin.INSWING,  "bowler_type": BowlerType.FAST_BOWLER},
    "yorker_middle":        {"line": Line.MIDDLE,       "length": Length.YORKER,        "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "bouncer_off":          {"line": Line.OFF_STUMP,    "length": Length.SHORT,         "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "bouncer_body":         {"line": Line.MIDDLE,       "length": Length.SHORT,         "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "outswing_off":         {"line": Line.OUTSIDE_OFF,  "length": Length.GOOD_LENGTH,   "pace": Pace.FAST,   "swing_spin": SwingSpin.OUTSWING, "bowler_type": BowlerType.SEAM_BOWLER},
    "inswing_middle":       {"line": Line.MIDDLE,       "length": Length.FULL,          "pace": Pace.MEDIUM, "swing_spin": SwingSpin.INSWING,  "bowler_type": BowlerType.SEAM_BOWLER},
    "full_outside_off":     {"line": Line.OUTSIDE_OFF,  "length": Length.FULL,          "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "short_outside_off":    {"line": Line.OUTSIDE_OFF,  "length": Length.SHORT,         "pace": Pace.FAST,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    # Spin deliveries
    "off_spin_good":        {"line": Line.OFF_STUMP,    "length": Length.GOOD_LENGTH,   "pace": Pace.SLOW,   "swing_spin": SwingSpin.OFF_SPIN, "bowler_type": BowlerType.OFF_SPINNER},
    "off_spin_full":        {"line": Line.MIDDLE,       "length": Length.FULL,          "pace": Pace.SLOW,   "swing_spin": SwingSpin.OFF_SPIN, "bowler_type": BowlerType.OFF_SPINNER},
    "leg_spin_good":        {"line": Line.OUTSIDE_OFF,  "length": Length.GOOD_LENGTH,   "pace": Pace.SLOW,   "swing_spin": SwingSpin.LEG_SPIN, "bowler_type": BowlerType.LEG_SPINNER},
    "googly":               {"line": Line.MIDDLE,       "length": Length.GOOD_LENGTH,   "pace": Pace.SLOW,   "swing_spin": SwingSpin.GOOGLY,   "bowler_type": BowlerType.LEG_SPINNER},
    "slow_short_off":       {"line": Line.OFF_STUMP,    "length": Length.SHORT,         "pace": Pace.SLOW,   "swing_spin": SwingSpin.OFF_SPIN, "bowler_type": BowlerType.OFF_SPINNER},
    # Variation / slower balls
    "slower_ball_full":     {"line": Line.OFF_STUMP,    "length": Length.FULL,          "pace": Pace.SLOW,   "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
    "full_toss_middle":     {"line": Line.MIDDLE,       "length": Length.FULL_TOSS,     "pace": Pace.MEDIUM, "swing_spin": SwingSpin.NONE,     "bowler_type": BowlerType.FAST_BOWLER},
}


class DeliverySystem:
    """
    Constructs Delivery objects from named templates or explicit parameters.
    Used by AIBowler to generate deliveries.
    """

    @staticmethod
    def from_template(name: str) -> Delivery:
        if name not in DELIVERY_TEMPLATES:
            raise ValueError(f"Unknown delivery template: '{name}'. "
                             f"Valid options: {list(DELIVERY_TEMPLATES.keys())}")
        params = DELIVERY_TEMPLATES[name]
        return Delivery(**params)

    @staticmethod
    def random_delivery() -> Delivery:
        """Return a completely random delivery (for baseline testing)."""
        return Delivery(
            line        = random.choice(list(Line)),
            length      = random.choice(list(Length)),
            pace        = random.choice(list(Pace)),
            swing_spin  = random.choice(list(SwingSpin)),
            bowler_type = random.choice(list(BowlerType)),
        )

    @staticmethod
    def weighted_random(weights: dict[str, float]) -> Delivery:
        """
        Select a delivery template from a weighted dictionary.
        weights: {"good_length_off": 0.4, "yorker_inswing": 0.3, ...}
        Values do not need to sum to 1 — they are normalised internally.
        """
        names   = list(weights.keys())
        probs   = list(weights.values())
        total   = sum(probs)
        probs   = [p / total for p in probs]
        chosen  = random.choices(names, weights=probs, k=1)[0]
        return DeliverySystem.from_template(chosen)

    @staticmethod
    def list_templates() -> list[str]:
        return list(DELIVERY_TEMPLATES.keys())

    @staticmethod
    def describe(delivery: Delivery) -> str:
        """Return a plain English description of a delivery for commentary."""
        length_words = {
            Length.YORKER:        "a toe-crushing yorker",
            Length.FULL_TOSS:     "a full toss",
            Length.FULL:          "a full delivery",
            Length.GOOD_LENGTH:   "a good-length ball",
            Length.SHORT_OF_GOOD: "a ball short of a length",
            Length.SHORT:         "a short-pitched delivery",
        }
        line_words = {
            Line.WIDE_OUTSIDE_OFF: "well outside off stump",
            Line.OUTSIDE_OFF:      "outside off stump",
            Line.OFF_STUMP:        "on off stump",
            Line.MIDDLE:           "on middle stump",
            Line.LEG_STUMP:        "on leg stump",
            Line.OUTSIDE_LEG:      "outside leg stump",
        }
        spin_words = {
            SwingSpin.INSWING:  " swinging back in",
            SwingSpin.OUTSWING: " moving away",
            SwingSpin.OFF_SPIN: " turning away",
            SwingSpin.LEG_SPIN: " turning in",
            SwingSpin.GOOGLY:   " — a googly!",
            SwingSpin.NONE:     "",
        }
        pace_str = delivery.pace.value
        base     = length_words.get(delivery.length, "a delivery")
        line_str = line_words.get(delivery.line, "")
        spin_str = spin_words.get(delivery.swing_spin, "")
        return f"{pace_str} {base} {line_str}{spin_str}".strip()
```

---

## 8. Step 4 — Build the Field Setter

The field setter places 10 fielders on the pitch based on delivery type, match situation, and player weakness stats.

Create `phase4_game/field.py`:

```python
import json
import os
import random
from phase4_game.entities import (
    Field, FieldPosition, Delivery, PlayerStats,
    Length, Line, SwingSpin, BowlerType
)


# ── Standard field presets ────────────────────────────────────────────────────
# Each preset is a list of FieldPosition dicts.
# angle_deg: 0=straight, clockwise. radius: 0=crease, 1=boundary.

STANDARD_FIELDS: dict[str, list[dict]] = {

    "attacking_off_side": [
        {"name": "slip_1",       "angle_deg": 20,  "radius": 0.35, "catching": True},
        {"name": "slip_2",       "angle_deg": 25,  "radius": 0.35, "catching": True},
        {"name": "gully",        "angle_deg": 60,  "radius": 0.35, "catching": True},
        {"name": "point",        "angle_deg": 90,  "radius": 0.60, "catching": False},
        {"name": "cover",        "angle_deg": 135, "radius": 0.70, "catching": False},
        {"name": "extra_cover",  "angle_deg": 150, "radius": 0.65, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.65, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.65, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.65, "catching": False},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.75, "catching": False},
    ],

    "leg_side_trap": [
        {"name": "slip_1",       "angle_deg": 20,  "radius": 0.35, "catching": True},
        {"name": "third_man",    "angle_deg": 30,  "radius": 0.80, "catching": False},
        {"name": "point",        "angle_deg": 90,  "radius": 0.65, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.65, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.65, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.55, "catching": False},
        {"name": "square_leg",   "angle_deg": 270, "radius": 0.55, "catching": True},
        {"name": "leg_gully",    "angle_deg": 300, "radius": 0.40, "catching": True},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.75, "catching": False},
        {"name": "deep_fine_leg","angle_deg": 340, "radius": 0.90, "catching": False},
    ],

    "bouncer_trap": [
        {"name": "slip_1",       "angle_deg": 20,  "radius": 0.35, "catching": True},
        {"name": "gully",        "angle_deg": 60,  "radius": 0.35, "catching": True},
        {"name": "point",        "angle_deg": 90,  "radius": 0.60, "catching": False},
        {"name": "deep_point",   "angle_deg": 95,  "radius": 0.90, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.65, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.65, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.65, "catching": False},
        {"name": "square_leg",   "angle_deg": 270, "radius": 0.55, "catching": True},
        {"name": "deep_sq_leg",  "angle_deg": 275, "radius": 0.90, "catching": False},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.80, "catching": False},
    ],

    "yorker_defense": [
        {"name": "third_man",    "angle_deg": 30,  "radius": 0.85, "catching": False},
        {"name": "point",        "angle_deg": 90,  "radius": 0.70, "catching": False},
        {"name": "cover",        "angle_deg": 135, "radius": 0.75, "catching": False},
        {"name": "extra_cover",  "angle_deg": 150, "radius": 0.70, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.60, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.60, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.70, "catching": False},
        {"name": "square_leg",   "angle_deg": 270, "radius": 0.70, "catching": False},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.80, "catching": False},
        {"name": "long_on",      "angle_deg": 195, "radius": 0.90, "catching": False},
    ],

    "spin_attack": [
        {"name": "slip_1",       "angle_deg": 20,  "radius": 0.35, "catching": True},
        {"name": "silly_point",  "angle_deg": 80,  "radius": 0.20, "catching": True},
        {"name": "point",        "angle_deg": 90,  "radius": 0.55, "catching": False},
        {"name": "cover",        "angle_deg": 135, "radius": 0.65, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.55, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.55, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.55, "catching": False},
        {"name": "short_leg",    "angle_deg": 260, "radius": 0.20, "catching": True},
        {"name": "square_leg",   "angle_deg": 270, "radius": 0.55, "catching": False},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.80, "catching": False},
    ],

    "defensive_circle": [
        {"name": "third_man",    "angle_deg": 30,  "radius": 0.85, "catching": False},
        {"name": "point",        "angle_deg": 90,  "radius": 0.75, "catching": False},
        {"name": "cover",        "angle_deg": 135, "radius": 0.80, "catching": False},
        {"name": "extra_cover",  "angle_deg": 150, "radius": 0.80, "catching": False},
        {"name": "mid_off",      "angle_deg": 160, "radius": 0.75, "catching": False},
        {"name": "long_off",     "angle_deg": 165, "radius": 0.92, "catching": False},
        {"name": "long_on",      "angle_deg": 195, "radius": 0.92, "catching": False},
        {"name": "mid_on",       "angle_deg": 200, "radius": 0.75, "catching": False},
        {"name": "mid_wicket",   "angle_deg": 225, "radius": 0.75, "catching": False},
        {"name": "fine_leg",     "angle_deg": 330, "radius": 0.85, "catching": False},
    ],
}


class FieldSetter:
    """
    Selects and returns a Field based on delivery type and player stats.
    Core logic: the AI identifies what the player hits well and plugs those gaps.
    """

    PRESET_DIR = "data/field_presets"

    def __init__(self):
        os.makedirs(self.PRESET_DIR, exist_ok=True)
        self._save_presets_to_disk()

    def _save_presets_to_disk(self):
        """Persist STANDARD_FIELDS to JSON for inspection and editing."""
        for name, positions in STANDARD_FIELDS.items():
            path = os.path.join(self.PRESET_DIR, f"{name}.json")
            if not os.path.exists(path):
                with open(path, "w") as f:
                    json.dump({"preset_name": name, "positions": positions}, f, indent=2)

    def load_preset(self, preset_name: str) -> Field:
        """Load a preset by name from STANDARD_FIELDS or disk."""
        if preset_name in STANDARD_FIELDS:
            positions = [FieldPosition(**p) for p in STANDARD_FIELDS[preset_name]]
            return Field(positions=positions, preset_name=preset_name)

        path = os.path.join(self.PRESET_DIR, f"{preset_name}.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            positions = [FieldPosition(**p) for p in data["positions"]]
            return Field(positions=positions, preset_name=preset_name)

        raise ValueError(f"Unknown field preset: '{preset_name}'")

    def select_field(self,
                     delivery:    Delivery,
                     player_stats: PlayerStats,
                     match_over:  int,
                     total_overs: int) -> Field:
        """
        Main method: choose the best field for the current ball.

        Decision logic:
        1. Match phase (early overs → attacking, death overs → defensive)
        2. Delivery type (yorker → plug on-side, bouncer → legside trap)
        3. Player weakness (if player hits covers well → post deep cover)
        4. Current form (if player is set → more attacking field)
        """
        match_progress = match_over / max(total_overs, 1)

        # ── Step 1: Base field on delivery type ───────────────────────────────
        if delivery.length == Length.YORKER:
            preset = "yorker_defense"
        elif delivery.length == Length.SHORT:
            preset = "bouncer_trap"
        elif delivery.swing_spin in (SwingSpin.OFF_SPIN, SwingSpin.LEG_SPIN, SwingSpin.GOOGLY):
            preset = "spin_attack"
        elif delivery.line in (Line.MIDDLE, Line.LEG_STUMP):
            preset = "leg_side_trap"
        else:
            preset = "attacking_off_side"

        # ── Step 2: Override for death overs (last 5 overs) ──────────────────
        if match_progress > 0.75:
            preset = "defensive_circle"

        # ── Step 3: Adjust for player strength ───────────────────────────────
        dangerous = player_stats.most_dangerous_shot()
        if dangerous == "cover_drive" and preset == "attacking_off_side":
            # Extra cover fielder — modify field slightly
            preset = "defensive_circle"   # full ring to deny boundaries

        field = self.load_preset(preset)

        # ── Step 4: Randomise radius slightly for realism ────────────────────
        for pos in field.positions:
            pos.radius = min(1.0, max(0.15, pos.radius + random.uniform(-0.05, 0.05)))

        return field

    @staticmethod
    def describe_field(field: Field) -> str:
        """Return a readable field description for terminal display."""
        catching = [p.name for p in field.positions if p.catching]
        outfield = [p.name for p in field.positions if not p.catching]
        lines    = [f"Field preset: {field.preset_name}"]
        if catching:
            lines.append(f"  Catching: {', '.join(catching)}")
        lines.append(f"  Outfield: {', '.join(outfield)}")
        return "\n".join(lines)
```

---

## 9. Step 5 — Build the Scoring Matrix

The scoring matrix is the mathematical heart of the game. It maps (shot_type, delivery_type, field_coverage) → outcome probability distribution.

Create `phase4_game/scoring.py`:

```python
import random
from phase4_game.entities import (
    ShotResult, Delivery, Field, BallOutcome,
    ShotType, Length, Line, SwingSpin, ShotDirection
)


# ══════════════════════════════════════════════════════════════════════════════
#  SHOT → DIRECTION MAPPING
#  Each shot type maps to a primary direction (degrees) where the ball travels.
#  Used to check whether a fielder is covering that zone.
# ══════════════════════════════════════════════════════════════════════════════

SHOT_DIRECTION: dict[ShotType, float] = {
    ShotType.COVER_DRIVE:    135.0,   # cover region
    ShotType.PULL_SHOT:      270.0,   # square leg / mid-wicket
    ShotType.STRAIGHT_DRIVE:   5.0,   # straight down the ground
    ShotType.SWEEP:          270.0,   # square leg
    ShotType.CUT_SHOT:        80.0,   # point / backward point
    ShotType.FLICK:          225.0,   # mid-wicket
    ShotType.DEFEND:           0.0,   # stays in crease — no run direction
    ShotType.LEAVE:            0.0,   # no contact
    ShotType.UNCERTAIN:        0.0,
}

# Direction spread — shots don't always go exactly where intended
SHOT_DIRECTION_SPREAD: dict[ShotType, float] = {
    ShotType.COVER_DRIVE:    25.0,
    ShotType.PULL_SHOT:      35.0,
    ShotType.STRAIGHT_DRIVE: 15.0,
    ShotType.SWEEP:          40.0,
    ShotType.CUT_SHOT:       30.0,
    ShotType.FLICK:          30.0,
    ShotType.DEFEND:          0.0,
    ShotType.LEAVE:           0.0,
    ShotType.UNCERTAIN:      45.0,
}


# ══════════════════════════════════════════════════════════════════════════════
#  BASE OUTCOME PROBABILITY TABLES
#  Format: {outcome: probability}  (must sum to 1.0)
#  These are base probs BEFORE field adjustment.
#
#  Shot vs delivery matchups:
#    "natural"  = shot is the natural response to this delivery (easy to hit)
#    "forced"   = shot is possible but awkward
#    "wrong"    = wrong shot for this delivery (high wicket risk)
# ══════════════════════════════════════════════════════════════════════════════

def _probs(w6, w4, w3, w2, w1, w0, wW) -> dict[str, float]:
    """Normalise raw weights into a probability dict."""
    total  = w6 + w4 + w3 + w2 + w1 + w0 + wW
    return {
        "6": w6 / total, "4": w4 / total, "3": w3 / total,
        "2": w2 / total, "1": w1 / total, "0": w0 / total, "W": wW / total,
    }


# Base probability tables keyed by (ShotType, difficulty)
# difficulty: "natural" | "forced" | "wrong"

BASE_PROBS: dict[tuple, dict[str, float]] = {

    # ── Cover drive ───────────────────────────────────────────────────────────
    (ShotType.COVER_DRIVE, "natural"): _probs(2, 35, 2, 8, 20, 18, 15),   # full outside off → good shot
    (ShotType.COVER_DRIVE, "forced"):  _probs(1, 15, 1, 6, 18, 25, 34),   # on middle → risky
    (ShotType.COVER_DRIVE, "wrong"):   _probs(0,  5, 0, 2,  8, 25, 60),   # short ball → very risky

    # ── Pull shot ─────────────────────────────────────────────────────────────
    (ShotType.PULL_SHOT, "natural"):   _probs(8, 30, 3, 8, 18, 18, 15),   # short ball → designed for this
    (ShotType.PULL_SHOT, "forced"):    _probs(3, 15, 2, 5, 15, 25, 35),   # good length → risky pull
    (ShotType.PULL_SHOT, "wrong"):     _probs(1,  5, 0, 2,  8, 25, 59),   # full ball → very risky

    # ── Straight drive ────────────────────────────────────────────────────────
    (ShotType.STRAIGHT_DRIVE, "natural"): _probs(3, 30, 3, 8, 22, 20, 14),
    (ShotType.STRAIGHT_DRIVE, "forced"):  _probs(1, 15, 2, 6, 18, 28, 30),
    (ShotType.STRAIGHT_DRIVE, "wrong"):   _probs(0,  5, 0, 2,  8, 30, 55),

    # ── Sweep ─────────────────────────────────────────────────────────────────
    (ShotType.SWEEP, "natural"):  _probs(4, 25, 2, 8, 22, 20, 19),        # full on leg → sweep zone
    (ShotType.SWEEP, "forced"):   _probs(2, 12, 1, 5, 15, 30, 35),
    (ShotType.SWEEP, "wrong"):    _probs(0,  4, 0, 2,  6, 30, 58),

    # ── Cut shot ──────────────────────────────────────────────────────────────
    (ShotType.CUT_SHOT, "natural"):  _probs(2, 35, 2, 8, 18, 18, 17),     # short outside off → cut
    (ShotType.CUT_SHOT, "forced"):   _probs(1, 15, 1, 5, 15, 28, 35),
    (ShotType.CUT_SHOT, "wrong"):    _probs(0,  5, 0, 2,  8, 30, 55),

    # ── Flick ─────────────────────────────────────────────────────────────────
    (ShotType.FLICK, "natural"):  _probs(5, 25, 2, 8, 20, 22, 18),        # full on leg → flick
    (ShotType.FLICK, "forced"):   _probs(2, 12, 1, 5, 15, 30, 35),
    (ShotType.FLICK, "wrong"):    _probs(0,  4, 0, 2,  8, 32, 54),

    # ── Defend ────────────────────────────────────────────────────────────────
    (ShotType.DEFEND, "natural"):  _probs(0, 0, 0, 0, 2, 88, 10),         # safe but few runs
    (ShotType.DEFEND, "forced"):   _probs(0, 0, 0, 0, 3, 82, 15),
    (ShotType.DEFEND, "wrong"):    _probs(0, 0, 0, 0, 1, 72, 27),

    # ── Leave ─────────────────────────────────────────────────────────────────
    (ShotType.LEAVE, "natural"):  _probs(0, 0, 0, 0, 0, 97, 3),           # almost always safe
    (ShotType.LEAVE, "forced"):   _probs(0, 0, 0, 0, 0, 80, 20),          # leaving a straight ball → lbw risk
    (ShotType.LEAVE, "wrong"):    _probs(0, 0, 0, 0, 0, 60, 40),

    # ── Uncertain (low-confidence prediction) ─────────────────────────────────
    (ShotType.UNCERTAIN, "natural"): _probs(1, 8, 1, 4, 15, 45, 26),
    (ShotType.UNCERTAIN, "forced"):  _probs(0, 5, 0, 3, 10, 45, 37),
    (ShotType.UNCERTAIN, "wrong"):   _probs(0, 3, 0, 2,  8, 40, 47),
}


# ══════════════════════════════════════════════════════════════════════════════
#  DIFFICULTY CLASSIFIER
#  Given a shot and delivery, classify as natural / forced / wrong.
# ══════════════════════════════════════════════════════════════════════════════

def classify_difficulty(shot: ShotType, delivery: Delivery) -> str:
    """
    Return "natural" | "forced" | "wrong" based on whether the shot
    is the correct response to the delivery.
    """

    line   = delivery.line
    length = delivery.length
    swing  = delivery.swing_spin

    # ── Cover drive: wants full, outside off ──────────────────────────────────
    if shot == ShotType.COVER_DRIVE:
        if length in (Length.FULL, Length.GOOD_LENGTH) and line in (Line.OFF_STUMP, Line.OUTSIDE_OFF):
            return "natural"
        elif length == Length.SHORT:
            return "wrong"
        return "forced"

    # ── Pull shot: wants short ball ───────────────────────────────────────────
    if shot == ShotType.PULL_SHOT:
        if length in (Length.SHORT, Length.SHORT_OF_GOOD):
            return "natural"
        elif length in (Length.FULL, Length.YORKER):
            return "wrong"
        return "forced"

    # ── Straight drive: wants full, middle ────────────────────────────────────
    if shot == ShotType.STRAIGHT_DRIVE:
        if length in (Length.FULL, Length.GOOD_LENGTH) and line == Line.MIDDLE:
            return "natural"
        elif length == Length.SHORT:
            return "wrong"
        return "forced"

    # ── Sweep: wants full/good length on leg / off-spin ───────────────────────
    if shot == ShotType.SWEEP:
        if length in (Length.FULL, Length.GOOD_LENGTH) and (
            line in (Line.LEG_STUMP, Line.MIDDLE) or
            swing in (SwingSpin.OFF_SPIN, SwingSpin.LEG_SPIN)
        ):
            return "natural"
        elif length == Length.SHORT:
            return "wrong"
        return "forced"

    # ── Cut shot: wants short, outside off ────────────────────────────────────
    if shot == ShotType.CUT_SHOT:
        if length in (Length.SHORT, Length.SHORT_OF_GOOD) and line in (Line.OUTSIDE_OFF, Line.OFF_STUMP):
            return "natural"
        elif length in (Length.FULL, Length.YORKER):
            return "wrong"
        return "forced"

    # ── Flick: wants full/good on leg ─────────────────────────────────────────
    if shot == ShotType.FLICK:
        if length in (Length.FULL, Length.GOOD_LENGTH) and line in (Line.LEG_STUMP, Line.OUTSIDE_LEG, Line.MIDDLE):
            return "natural"
        elif length == Length.SHORT and line in (Line.OFF_STUMP, Line.OUTSIDE_OFF):
            return "wrong"
        return "forced"

    # ── Defend: always valid but especially natural to good length ─────────────
    if shot == ShotType.DEFEND:
        if length == Length.GOOD_LENGTH:
            return "natural"
        elif length in (Length.YORKER, Length.FULL_TOSS):
            return "forced"
        return "natural"

    # ── Leave: natural only to wide balls ─────────────────────────────────────
    if shot == ShotType.LEAVE:
        if line == Line.WIDE_OUTSIDE_OFF:
            return "natural"
        elif line in (Line.MIDDLE, Line.LEG_STUMP):
            return "wrong"    # leaving a straight ball is dangerous (lbw)
        return "forced"

    return "forced"


# ══════════════════════════════════════════════════════════════════════════════
#  SCORING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

WICKET_TYPES = {
    "caught":  ["caught slip", "caught gully", "caught point", "caught cover",
                "caught mid-off", "caught mid-on", "caught mid-wicket",
                "caught fine leg", "caught keeper"],
    "bowled":  ["bowled through the gate", "bowled off inside edge",
                "bowled — beaten for pace"],
    "lbw":     ["lbw — caught on the crease", "lbw — swept across the line",
                "lbw — missed the flick"],
}

COMMENTARY_TEMPLATES = {
    "6":      ["{shot} — that's gone for six! Flat bat, maximum!",
               "Over the boundary for six! Tremendous strike!",
               "Six! {shot} — that's gone into the stands!"],
    "4":      ["{shot} — four! Pierces the gap perfectly!",
               "Cracking {shot} for four!",
               "Four runs! {shot} through the covers!"],
    "3":      ["{shot} — they run three! Good running between the wickets."],
    "2":      ["{shot} — two runs. Good placement."],
    "1":      ["{shot} — worked off the pads for a single.",
               "One run. {shot} — nudged into the gap."],
    "0":      ["Dot ball. {delivery} — well played, nothing to score.",
               "Good ball. {delivery} — defended stoutly.",
               "No run. {delivery} — beats the bat but misses the stumps."],
    "W":      ["{wicket_type}! {delivery} — and that's out!",
               "WICKET! {delivery} — {wicket_type}!",
               "He's out! {wicket_type} — the AI bowler strikes!"],
}


class ScoringEngine:
    """
    Converts (ShotResult + Delivery + Field) into a BallOutcome.

    Process:
    1. Classify shot difficulty against delivery
    2. Look up base probability distribution
    3. Apply field modifier (fielder in zone → reduce 4s, increase dots)
    4. Apply catching modifier (catching fielder in zone → increase wicket prob)
    5. Apply extras check (wide or no-ball)
    6. Sample outcome from final distribution
    7. Generate commentary
    """

    def compute_outcome(self,
                        shot:     ShotResult,
                        delivery: Delivery,
                        field:    Field) -> BallOutcome:

        # ── Handle no contact shots ───────────────────────────────────────────
        if shot.shot_type == ShotType.LEAVE:
            return self._handle_leave(shot, delivery)

        if shot.shot_type == ShotType.DEFEND:
            return self._handle_defend(shot, delivery, field)

        # ── 1. Difficulty classification ──────────────────────────────────────
        difficulty = classify_difficulty(shot.shot_type, delivery)

        # ── 2. Base probability lookup ────────────────────────────────────────
        key    = (shot.shot_type, difficulty)
        probs  = dict(BASE_PROBS.get(key, BASE_PROBS[(ShotType.UNCERTAIN, "forced")]))

        # ── 3. Compute shot direction with random spread ──────────────────────
        base_dir  = SHOT_DIRECTION.get(shot.shot_type, 0.0)
        spread    = SHOT_DIRECTION_SPREAD.get(shot.shot_type, 30.0)
        actual_dir = (base_dir + random.gauss(0, spread / 2)) % 360

        # ── 4. Field modifier ─────────────────────────────────────────────────
        fielder = field.get_fielder_at_angle(actual_dir, tolerance_deg=28)

        if fielder is not None:
            if fielder.catching:
                # Catching fielder in the shot zone → increase wicket probability
                probs["W"] = min(0.80, probs["W"] * 2.2)
                probs["4"] = probs["4"] * 0.3
                probs["6"] = probs["6"] * 0.2

            else:
                # Outfield fielder in zone → cuts off boundaries
                depth_factor = 1.0 - fielder.radius    # 0=boundary, 1=close

                if fielder.radius > 0.75:
                    # Deep fielder: stops 6s and most 4s, converts to 1–2
                    probs["6"] = probs["6"] * 0.1
                    probs["4"] = probs["4"] * 0.2
                    probs["2"] = probs["2"] + probs["4"] * 0.5
                    probs["1"] = probs["1"] + probs["4"] * 0.3
                else:
                    # Mid-range fielder: stops 4s, converts to singles
                    probs["6"] = probs["6"] * 0.3
                    probs["4"] = probs["4"] * 0.15
                    probs["1"] = probs["1"] + probs["4"] * 0.7

        # Renormalise
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}

        # ── 5. Swing/spin modifier ────────────────────────────────────────────
        if delivery.swing_spin in (SwingSpin.OUTSWING, SwingSpin.INSWING):
            probs["W"] = min(0.75, probs["W"] * 1.3)
            total      = sum(probs.values())
            probs      = {k: v / total for k, v in probs.items()}

        # ── 6. Sample outcome ─────────────────────────────────────────────────
        keys        = list(probs.keys())
        values      = list(probs.values())
        outcome_key = random.choices(keys, weights=values, k=1)[0]

        # ── 7. Build BallOutcome ──────────────────────────────────────────────
        return self._build_outcome(outcome_key, shot, delivery, field, fielder)

    def _handle_leave(self, shot: ShotResult, delivery: Delivery) -> BallOutcome:
        """Leaving the ball — no contact, check for lbw/wide."""
        difficulty = classify_difficulty(ShotType.LEAVE, delivery)
        if difficulty == "wrong" and random.random() < 0.30:
            return BallOutcome(
                runs=0, is_wicket=True, is_dot=False,
                is_boundary=False, is_six=False,
                wicket_type="lbw",
                commentary=f"LBW! Left the ball but it was missing nothing — plumb in front!"
            )
        return BallOutcome(
            runs=0, is_wicket=False, is_dot=True,
            is_boundary=False, is_six=False,
            commentary="Left alone outside off. Good leave."
        )

    def _handle_defend(self, shot: ShotResult, delivery: Delivery, field: Field) -> BallOutcome:
        """Defending — check for nick, block or occasional single."""
        # Chance of a thick edge on a difficult delivery
        if delivery.swing_spin != SwingSpin.NONE and random.random() < 0.12:
            return BallOutcome(
                runs=0, is_wicket=True, is_dot=False,
                is_boundary=False, is_six=False,
                wicket_type="caught keeper",
                commentary=f"Caught behind! The {delivery.swing_spin.value} deceived him — feathered edge to the keeper!"
            )
        # Occasionally the defend nudges for a single
        if random.random() < 0.08:
            return BallOutcome(
                runs=1, is_wicket=False, is_dot=False,
                is_boundary=False, is_six=False,
                commentary="Nudged off the pads — they scamper through for a single."
            )
        return BallOutcome(
            runs=0, is_wicket=False, is_dot=True,
            is_boundary=False, is_six=False,
            commentary="Defended solidly. Dot ball."
        )

    def _build_outcome(self,
                       key:      str,
                       shot:     ShotResult,
                       delivery: Delivery,
                       field:    Field,
                       fielder) -> BallOutcome:
        """Convert sampled outcome key into a full BallOutcome with commentary."""

        shot_name     = shot.shot_type.value.replace("_", " ")
        delivery_desc = DeliverySystem_describe(delivery)
        is_wicket     = (key == "W")

        if is_wicket:
            wicket_type = self._pick_wicket_type(shot, fielder)
            options     = COMMENTARY_TEMPLATES["W"]
            commentary  = random.choice(options).format(
                wicket_type=wicket_type, delivery=delivery_desc
            )
            return BallOutcome(
                runs=0, is_wicket=True, is_dot=False,
                is_boundary=False, is_six=False,
                wicket_type=wicket_type,
                commentary=commentary
            )

        runs = int(key)
        options    = COMMENTARY_TEMPLATES.get(key, ["Ball played."])
        commentary = random.choice(options).format(
            shot=shot_name, delivery=delivery_desc
        )

        return BallOutcome(
            runs       = runs,
            is_wicket  = False,
            is_dot     = (runs == 0),
            is_boundary= (runs in (4, 6)),
            is_six     = (runs == 6),
            commentary = commentary
        )

    def _pick_wicket_type(self, shot: ShotResult, fielder) -> str:
        """Choose a realistic dismissal type given the shot and field."""
        if fielder and fielder.catching:
            return f"caught {fielder.name.replace('_', ' ')}"

        if shot.shot_type in (ShotType.DEFEND, ShotType.LEAVE):
            return random.choice(WICKET_TYPES["bowled"] + WICKET_TYPES["lbw"])

        catching_options = WICKET_TYPES["caught"]
        return random.choice(catching_options + WICKET_TYPES["bowled"])


def DeliverySystem_describe(delivery: Delivery) -> str:
    """Thin wrapper — used inside scoring.py to avoid circular imports."""
    length_words = {
        "yorker": "a yorker", "full_toss": "a full toss",
        "full": "a full ball", "good_length": "a good-length delivery",
        "short_of_good": "a ball short of a length", "short": "a short ball",
    }
    return length_words.get(delivery.length.value, "a delivery")
```

---

## 10. Step 6 — Build the Rule-Based AI Bowler

The AI bowler analyses your shot history and constructs a weighted delivery plan designed to exploit your weaknesses.

Create `phase4_game/bowler.py`:

```python
import random
from phase4_game.entities import PlayerStats, Delivery, ShotType
from phase4_game.delivery import DeliverySystem, DELIVERY_TEMPLATES


class AIBowler:
    """
    Rule-based AI bowler that adapts its delivery selection
    based on the player's batting history and match situation.

    Strategy tiers (applied in priority order):
    1. Match situation override (death overs → yorkers)
    2. Recent form (player hitting freely → tighten line)
    3. Weakness exploitation (player loses wickets to specific deliveries)
    4. Strength countering (player hits covers well → avoid full outside off)
    5. Variation (never bowl same delivery 3 times in a row)
    """

    # Default delivery weight tables — baseline without player data
    DEFAULT_WEIGHTS: dict[str, float] = {
        "good_length_off":    0.20,
        "good_length_middle": 0.10,
        "outswing_off":       0.15,
        "inswing_middle":     0.10,
        "yorker_inswing":     0.08,
        "bouncer_off":        0.07,
        "full_outside_off":   0.08,
        "short_outside_off":  0.06,
        "slower_ball_full":   0.06,
        "off_spin_good":      0.05,
        "leg_spin_good":      0.05,
    }

    def __init__(self):
        self._last_deliveries: list[str] = []   # rolling last 5 delivery names
        self._over_count:      int = 0

    def select_delivery(self,
                        player_stats:  PlayerStats,
                        match_over:    int,
                        total_overs:   int,
                        balls_in_over: int) -> tuple[Delivery, str]:
        """
        Select the next delivery.
        Returns: (Delivery object, template_name)
        """
        self._over_count = match_over
        weights          = dict(self.DEFAULT_WEIGHTS)

        # ── RULE 1: Death overs (last 5) → heavy yorker bias ─────────────────
        match_progress = match_over / max(total_overs, 1)
        if match_progress >= 0.75:
            weights["yorker_inswing"]  *= 4.0
            weights["yorker_middle"]   = weights.get("yorker_middle", 0.05) * 5.0
            weights["slower_ball_full"]*= 2.0
            weights["full_outside_off"]*= 0.3   # less width to drive

        # ── RULE 2: Last ball of over → variation ball ─────────────────────────
        if balls_in_over == 5:
            weights["slower_ball_full"] *= 2.5
            weights["bouncer_off"]      *= 2.0
            weights["googly"]            = weights.get("googly", 0.03) * 3.0

        # ── RULE 3: Player hitting freely (strike rate > 100) → tighten ───────
        if player_stats.strike_rate > 100 and player_stats.balls_faced >= 6:
            weights["good_length_off"]   *= 1.5
            weights["good_length_middle"]*= 1.5
            weights["full_outside_off"]  *= 0.4    # don't give free drive
            weights["full_toss_middle"]   = 0.0    # never give free hit when under pressure

        # ── RULE 4: Exploit wicket-taking deliveries ───────────────────────────
        weakest = player_stats.weakest_shot()
        if weakest == "cover_drive":
            # Player loses wickets driving — more outswing off stump
            weights["outswing_off"]  *= 2.5
            weights["good_length_off"]*= 1.8
        elif weakest == "pull_shot":
            # Player mistimes pull — more bouncers
            weights["bouncer_off"]   *= 3.0
            weights["bouncer_body"]   = weights.get("bouncer_body", 0.05) * 3.0
        elif weakest == "sweep":
            # Player sweeps recklessly — introduce spinners
            weights["off_spin_good"] *= 3.0
            weights["slow_short_off"]*= 2.0
        elif weakest == "flick":
            # Player top-edges the flick — more leg-stump line
            weights["inswing_middle"]*= 2.5
            weights["yorker_inswing"]*= 2.0
        elif weakest == "cut_shot":
            # Player cuts poorly — short outside off
            weights["short_outside_off"] *= 3.0

        # ── RULE 5: Counter dangerous shots ───────────────────────────────────
        dangerous = player_stats.most_dangerous_shot()
        if dangerous == "cover_drive":
            weights["full_outside_off"] *= 0.2   # deny width
            weights["yorker_inswing"]   *= 1.5
        elif dangerous == "pull_shot":
            weights["bouncer_off"]  *= 0.4       # avoid giving him the short ball
            weights["good_length_middle"] *= 1.5

        # ── RULE 6: No-repeat — avoid same delivery 3 times in a row ──────────
        if len(self._last_deliveries) >= 2:
            if self._last_deliveries[-1] == self._last_deliveries[-2]:
                last = self._last_deliveries[-1]
                weights[last] = weights.get(last, 1.0) * 0.1   # heavily penalise

        # ── RULE 7: Zero out any negative weights ──────────────────────────────
        weights = {k: max(v, 0.0) for k, v in weights.items()
                   if k in DELIVERY_TEMPLATES}

        if not any(v > 0 for v in weights.values()):
            weights = dict(self.DEFAULT_WEIGHTS)   # fallback

        # ── Select delivery ────────────────────────────────────────────────────
        delivery      = DeliverySystem.weighted_random(weights)
        template_name = self._find_template_name(delivery)

        self._last_deliveries.append(template_name)
        if len(self._last_deliveries) > 5:
            self._last_deliveries.pop(0)

        return delivery, template_name

    def _find_template_name(self, delivery: Delivery) -> str:
        """Reverse-lookup: find template name matching a Delivery object."""
        for name, params in DELIVERY_TEMPLATES.items():
            if (params["line"] == delivery.line and
                params["length"] == delivery.length and
                params["pace"] == delivery.pace):
                return name
        return "custom"

    def announce_delivery(self, delivery: Delivery, template_name: str) -> str:
        """Generate a pre-ball commentary announcement."""
        from phase4_game.delivery import DeliverySystem
        desc = DeliverySystem.describe(delivery)
        strats = [
            f"The AI bowler runs in… bowling {desc}.",
            f"Coming in hard — {desc}.",
            f"Changes it up — {desc}.",
            f"Probing away — {desc}.",
        ]
        return random.choice(strats)
```

---

## 11. Step 7 — Build the Game State Manager

Create `phase4_game/game_state.py`:

```python
from dataclasses import dataclass, field
from typing import List, Optional
from phase4_game.entities import BallOutcome, ShotResult, Delivery, PlayerStats


@dataclass
class BallRecord:
    """Full record of one ball — stored in game history."""
    over:        int
    ball:        int
    delivery:    dict
    shot:        dict
    outcome:     dict
    commentary:  str


@dataclass
class GameState:
    """Complete state of the match at any point."""
    # Match config
    total_overs:    int = 10
    target_runs:    Optional[int] = None   # for 2nd innings chase

    # Current state
    runs:           int = 0
    wickets:        int = 0
    current_over:   int = 0
    balls_in_over:  int = 0
    total_balls:    int = 0

    # Ball-by-ball history
    history:        List[BallRecord] = field(default_factory=list)

    # Player stats (for AI decisions)
    player_stats:   PlayerStats = field(default_factory=PlayerStats)

    # Extras
    wides:          int = 0
    no_balls:       int = 0

    @property
    def is_over(self) -> bool:
        """Match is complete if overs exhausted or all wickets fallen."""
        return self.current_over >= self.total_overs or self.wickets >= 10

    @property
    def run_rate(self) -> float:
        overs_bowled = self.current_over + self.balls_in_over / 6.0
        if overs_bowled == 0:
            return 0.0
        return self.runs / overs_bowled

    @property
    def balls_remaining(self) -> int:
        total = self.total_overs * 6
        return total - self.total_balls

    @property
    def required_rate(self) -> Optional[float]:
        if self.target_runs is None:
            return None
        needed = self.target_runs - self.runs
        overs  = self.balls_remaining / 6.0
        if overs <= 0:
            return float("inf")
        return needed / overs

    @property
    def over_string(self) -> str:
        return f"{self.current_over}.{self.balls_in_over}"

    def scoreboard(self) -> str:
        lines = [
            f"  Score:      {self.runs}/{self.wickets}",
            f"  Overs:      {self.over_string} / {self.total_overs}.0",
            f"  Run rate:   {self.run_rate:.2f}",
        ]
        if self.target_runs:
            needed = max(0, self.target_runs - self.runs)
            lines.append(f"  Target:     {self.target_runs}  (need {needed} from {self.balls_remaining} balls)")
            rr = self.required_rate
            if rr is not None:
                lines.append(f"  Req. rate:  {rr:.2f}")
        lines.append(f"  SR:         {self.player_stats.strike_rate:.1f}")
        lines.append(f"  Dot balls:  {self.player_stats.dot_ball_percentage:.0f}%")
        return "\n".join(lines)


class GameStateManager:
    """
    Updates GameState after each ball and checks for match events.
    """

    def apply_outcome(self,
                      state:    GameState,
                      outcome:  BallOutcome,
                      shot:     ShotResult,
                      delivery: Delivery) -> GameState:
        """Apply a ball outcome to the game state. Mutates state in place."""

        # ── Extras (wide / no-ball don't count as a ball faced) ──────────────
        if outcome.extras > 0 and outcome.extra_type in ("wide", "no_ball"):
            state.runs  += outcome.extras
            if outcome.extra_type == "wide":
                state.wides += 1
            else:
                state.no_balls += 1
            state.history.append(BallRecord(
                over       = state.current_over,
                ball       = state.balls_in_over,
                delivery   = delivery.to_dict(),
                shot       = shot.to_dict(),
                outcome    = outcome.to_dict(),
                commentary = outcome.commentary
            ))
            return state    # no ball increment for extras

        # ── Valid ball ────────────────────────────────────────────────────────
        state.runs       += outcome.runs
        state.total_balls+= 1
        state.balls_in_over += 1

        if outcome.is_wicket:
            state.wickets += 1

        # Update player stats
        state.player_stats.update(shot, outcome)

        # Log ball
        state.history.append(BallRecord(
            over       = state.current_over,
            ball       = state.balls_in_over,
            delivery   = delivery.to_dict(),
            shot       = shot.to_dict(),
            outcome    = outcome.to_dict(),
            commentary = outcome.commentary
        ))

        # ── Over completion ───────────────────────────────────────────────────
        if state.balls_in_over >= 6:
            state.current_over  += 1
            state.balls_in_over  = 0

        return state

    def check_match_events(self, state: GameState) -> list[str]:
        """Return list of notable events to announce (milestones, over end)."""
        events = []

        if state.player_stats.runs_scored in (50, 100, 150, 200):
            events.append(f"🏏 MILESTONE: {state.player_stats.runs_scored} runs!")

        if state.balls_in_over == 0 and state.current_over > 0:
            events.append(f"🔔 End of over {state.current_over}. "
                          f"Score: {state.runs}/{state.wickets}")

        if state.is_over:
            events.append("🏁 MATCH COMPLETE")

        return events
```

---

## 12. Step 8 — Build the Ball-by-Ball Logger

Create `phase4_game/logger.py`:

```python
import sqlite3
import os
import json
from datetime import datetime
from phase4_game.entities import BallOutcome, ShotResult, Delivery


DB_DIR = "data/game_logs"
os.makedirs(DB_DIR, exist_ok=True)

CREATE_MATCH_TABLE = """
CREATE TABLE IF NOT EXISTS match_info (
    id            INTEGER PRIMARY KEY,
    start_time    TEXT,
    total_overs   INTEGER,
    final_score   INTEGER DEFAULT 0,
    final_wickets INTEGER DEFAULT 0,
    completed     INTEGER DEFAULT 0
);
"""

CREATE_BALLS_TABLE = """
CREATE TABLE IF NOT EXISTS balls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id      INTEGER,
    over_num      INTEGER,
    ball_num      INTEGER,
    delivery_line TEXT,
    delivery_length TEXT,
    delivery_pace TEXT,
    delivery_swing TEXT,
    shot_type     TEXT,
    shot_confidence REAL,
    shot_direction  REAL,
    runs          INTEGER,
    is_wicket     INTEGER,
    is_boundary   INTEGER,
    wicket_type   TEXT,
    commentary    TEXT,
    timestamp     TEXT,
    FOREIGN KEY (match_id) REFERENCES match_info(id)
);
"""


class BallLogger:
    """Persists every ball to a SQLite database for post-match analysis."""

    def __init__(self, total_overs: int = 10):
        timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.db_path = os.path.join(DB_DIR, f"match_{timestamp}.db")
        self.conn    = sqlite3.connect(self.db_path)
        self._init_db()
        self.match_id    = self._create_match(total_overs)
        self.ball_count  = 0
        print(f"  Match log: {self.db_path}")

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute(CREATE_MATCH_TABLE)
        cur.execute(CREATE_BALLS_TABLE)
        self.conn.commit()

    def _create_match(self, total_overs: int) -> int:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO match_info (start_time, total_overs) VALUES (?, ?)",
            (datetime.now().isoformat(), total_overs)
        )
        self.conn.commit()
        return cur.lastrowid

    def log_ball(self,
                 over_num:  int,
                 ball_num:  int,
                 delivery:  Delivery,
                 shot:      ShotResult,
                 outcome:   BallOutcome):
        """Insert one ball record."""
        self.ball_count += 1
        cur = self.conn.cursor()
        cur.execute("""
            INSERT INTO balls (
                match_id, over_num, ball_num,
                delivery_line, delivery_length, delivery_pace, delivery_swing,
                shot_type, shot_confidence, shot_direction,
                runs, is_wicket, is_boundary, wicket_type, commentary, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            self.match_id,
            over_num, ball_num,
            delivery.line.value, delivery.length.value,
            delivery.pace.value, delivery.swing_spin.value,
            shot.shot_type.value, round(shot.confidence, 4), round(shot.direction_deg, 1),
            outcome.runs, int(outcome.is_wicket), int(outcome.is_boundary),
            outcome.wicket_type, outcome.commentary,
            datetime.now().isoformat()
        ))
        self.conn.commit()

    def finalise(self, final_score: int, final_wickets: int):
        """Mark match as complete with final score."""
        self.conn.execute(
            "UPDATE match_info SET final_score=?, final_wickets=?, completed=1 WHERE id=?",
            (final_score, final_wickets, self.match_id)
        )
        self.conn.commit()
        self.conn.close()
        print(f"\n  Match log saved: {self.db_path}  ({self.ball_count} balls)")

    def get_summary(self) -> dict:
        """Read back a quick match summary from the database."""
        conn = sqlite3.connect(self.db_path)
        cur  = conn.cursor()
        cur.execute("SELECT * FROM match_info WHERE id=?", (self.match_id,))
        match = cur.fetchone()
        cur.execute("SELECT COUNT(*) FROM balls WHERE match_id=?", (self.match_id,))
        ball_count = cur.fetchone()[0]
        conn.close()
        return {"match": match, "balls": ball_count}
```

---

## 13. Step 9 — Wire Everything Into the Game Loop

Create `phase4_game/pitch_map.py` for the field visualiser:

```python
import cv2
import numpy as np
import math
from phase4_game.entities import Field, ShotResult, BallOutcome


class PitchMapVisualiser:
    """
    Draws a top-down circular cricket field on an OpenCV frame.
    Shows fielder positions and the trajectory of the last shot.
    """

    SIZE     = 500     # canvas size in pixels
    CENTRE   = (250, 250)
    BOUNDARY = 220     # boundary radius in pixels

    FIELDER_COLOUR   = (0, 180, 255)
    CATCHING_COLOUR  = (0, 80, 255)
    SHOT_COLOUR      = (50, 255, 100)
    PITCH_COLOUR     = (30, 100, 30)
    GRASS_COLOUR     = (20, 80, 20)

    def draw_field(self,
                   field:       Field,
                   last_shot:   ShotResult = None,
                   last_outcome: BallOutcome = None) -> np.ndarray:

        canvas = np.zeros((self.SIZE, self.SIZE, 3), dtype=np.uint8)

        # Background grass
        cv2.circle(canvas, self.CENTRE, self.BOUNDARY + 10,
                   self.GRASS_COLOUR, -1)

        # Boundary circle
        cv2.circle(canvas, self.CENTRE, self.BOUNDARY,
                   (255, 255, 255), 2)

        # 30-yard inner circle
        inner_r = int(self.BOUNDARY * 0.45)
        cv2.circle(canvas, self.CENTRE, inner_r, (180, 180, 180), 1)

        # Pitch rectangle
        pitch_half_w, pitch_half_h = 12, 60
        cv2.rectangle(
            canvas,
            (self.CENTRE[0] - pitch_half_w, self.CENTRE[1] - pitch_half_h),
            (self.CENTRE[0] + pitch_half_w, self.CENTRE[1] + pitch_half_h),
            (60, 140, 60), -1
        )
        cv2.rectangle(
            canvas,
            (self.CENTRE[0] - pitch_half_w, self.CENTRE[1] - pitch_half_h),
            (self.CENTRE[0] + pitch_half_w, self.CENTRE[1] + pitch_half_h),
            (200, 200, 200), 1
        )

        # Creases
        for y_offset in (-55, 55):
            cv2.line(canvas,
                     (self.CENTRE[0] - pitch_half_w, self.CENTRE[1] + y_offset),
                     (self.CENTRE[0] + pitch_half_w, self.CENTRE[1] + y_offset),
                     (220, 220, 220), 1)

        # Stumps dot
        cv2.circle(canvas, self.CENTRE, 4, (220, 220, 150), -1)

        # Fielders
        for fp in field.positions:
            angle_rad = math.radians(fp.angle_deg - 90)  # 0=top → straight
            r_px      = int(fp.radius * self.BOUNDARY)
            fx = int(self.CENTRE[0] + r_px * math.cos(angle_rad))
            fy = int(self.CENTRE[1] + r_px * math.sin(angle_rad))
            colour = self.CATCHING_COLOUR if fp.catching else self.FIELDER_COLOUR
            cv2.circle(canvas, (fx, fy), 10, colour, -1)
            cv2.circle(canvas, (fx, fy), 10, (255, 255, 255), 1)
            short_name = fp.name[:6]
            cv2.putText(canvas, short_name, (fx - 18, fy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

        # Shot trajectory
        if last_shot and last_outcome and not last_outcome.is_wicket:
            angle_rad = math.radians(last_shot.direction_deg - 90)
            if last_outcome.is_six:
                end_r = self.BOUNDARY + 20
                tip_colour = (0, 255, 255)
            elif last_outcome.is_boundary:
                end_r = self.BOUNDARY - 5
                tip_colour = (0, 200, 255)
            else:
                end_r = int(self.BOUNDARY * (0.2 + last_outcome.runs * 0.15))
                tip_colour = self.SHOT_COLOUR

            ex = int(self.CENTRE[0] + end_r * math.cos(angle_rad))
            ey = int(self.CENTRE[1] + end_r * math.sin(angle_rad))

            cv2.arrowedLine(canvas, self.CENTRE, (ex, ey),
                            self.SHOT_COLOUR, 2, tipLength=0.15)
            cv2.circle(canvas, (ex, ey), 6, tip_colour, -1)

        # Outcome label
        if last_outcome:
            if last_outcome.is_wicket:
                label = "WICKET!"
                col   = (0, 0, 255)
            elif last_outcome.is_six:
                label = "SIX!"
                col   = (0, 255, 255)
            elif last_outcome.is_boundary:
                label = "FOUR!"
                col   = (0, 200, 255)
            else:
                label = f"{last_outcome.runs} run{'s' if last_outcome.runs != 1 else ''}"
                col   = (200, 255, 200)
            cv2.putText(canvas, label, (10, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, col, 2)

        return canvas
```

---

## 14. Step 10 — Visualise the Pitch Map and Field

Test the field visualiser standalone before integrating:

```python
# quick_field_test.py  (run from cricket-ai/ root)
import cv2
from phase4_game.entities import Field, FieldPosition, ShotResult, ShotType, BallOutcome
from phase4_game.field    import FieldSetter
from phase4_game.pitch_map import PitchMapVisualiser
from phase4_game.entities  import PlayerStats
from phase4_game.delivery  import DeliverySystem

fs   = FieldSetter()
vis  = PitchMapVisualiser()
ps   = PlayerStats()
dl   = DeliverySystem.from_template("good_length_off")
field= fs.select_field(dl, ps, match_over=3, total_overs=10)

shot = ShotResult(
    shot_type=ShotType.COVER_DRIVE,
    confidence=0.92,
    direction_deg=135.0,
    all_probs={}
)
outcome = BallOutcome(runs=4, is_wicket=False, is_dot=False, is_boundary=True, is_six=False)

canvas = vis.draw_field(field, shot, outcome)
cv2.imshow("Pitch Map Test", canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

## 15. Step 11 — Full Playable Game Runner

This is the complete game loop — combining the webcam, model, AI bowler, scoring engine, game state and visualiser into one playable script.

Create `phase4_game/game_runner.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import torch
import json
import collections
import time
import os
from colorama import Fore, Style, init as colorama_init

colorama_init()

from phase3_model.model    import CricketShotLSTM
from phase4_game.entities  import (
    ShotResult, ShotType, PlayerStats, GameState
)
from phase4_game.delivery  import DeliverySystem
from phase4_game.field     import FieldSetter
from phase4_game.scoring   import ScoringEngine
from phase4_game.bowler    import AIBowler
from phase4_game.game_state import GameStateManager
from phase4_game.logger    import BallLogger
from phase4_game.pitch_map import PitchMapVisualiser

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH     = "models/shot_classifier.pt"
CONFIG_PATH    = "models/shot_classifier_config.json"
LABEL_MAP_PATH = "data/label_map.json"
NORM_MEAN_PATH = "models/norm_mean.npy"
NORM_STD_PATH  = "models/norm_std.npy"

SEQUENCE_LENGTH      = 30
CONFIDENCE_THRESHOLD = 0.60
TOTAL_OVERS          = 10
CAMERA_INDEX         = 0

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def load_model_resources():
    device = torch.device("cpu")
    model  = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    norm_mean = np.load(NORM_MEAN_PATH)
    norm_std  = np.load(NORM_STD_PATH)

    return model, idx_to_label, norm_mean, norm_std, device


def extract_keypoints(results) -> np.ndarray | None:
    if not results.pose_landmarks:
        return None
    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility]
         for lm in results.pose_landmarks.landmark]
    ).flatten().astype(np.float32)


@torch.no_grad()
def run_inference(model, sequence, norm_mean, norm_std,
                  idx_to_label, device) -> ShotResult:
    seq_norm = (sequence - norm_mean.squeeze()) / norm_std.squeeze()
    tensor   = torch.from_numpy(seq_norm.astype(np.float32)).unsqueeze(0).to(device)
    probs    = model.predict_proba(tensor).squeeze(0).numpy()
    top_idx  = int(probs.argmax())
    label    = idx_to_label[top_idx]
    conf     = float(probs[top_idx])

    try:
        shot_type = ShotType(label)
    except ValueError:
        shot_type = ShotType.UNCERTAIN

    if conf < CONFIDENCE_THRESHOLD:
        shot_type = ShotType.UNCERTAIN

    from phase4_game.scoring import SHOT_DIRECTION, SHOT_DIRECTION_SPREAD
    import random, math
    base_dir  = SHOT_DIRECTION.get(shot_type, 0.0)
    spread    = SHOT_DIRECTION_SPREAD.get(shot_type, 30.0)
    direction = (base_dir + random.gauss(0, spread / 3)) % 360

    return ShotResult(
        shot_type    = shot_type,
        confidence   = conf,
        direction_deg= direction,
        all_probs    = {idx_to_label[i]: float(probs[i]) for i in range(len(probs))}
    )


def print_ball_result(ball_num, delivery, shot, outcome, state):
    """Pretty-print one ball's result to the terminal."""
    print(f"\n  {Fore.CYAN}Ball {ball_num}{Style.RESET_ALL}")
    print(f"  Delivery: {Fore.YELLOW}{DeliverySystem.describe(delivery)}{Style.RESET_ALL}")
    print(f"  Shot:     {Fore.GREEN}{shot.shot_type.value.replace('_',' ')} "
          f"({shot.confidence*100:.0f}% conf){Style.RESET_ALL}")
    if outcome.is_wicket:
        print(f"  Result:   {Fore.RED}WICKET — {outcome.wicket_type}!{Style.RESET_ALL}")
    elif outcome.is_six:
        print(f"  Result:   {Fore.MAGENTA}SIX!{Style.RESET_ALL}")
    elif outcome.is_boundary:
        print(f"  Result:   {Fore.BLUE}FOUR!{Style.RESET_ALL}")
    else:
        runs_str = f"{outcome.runs} run{'s' if outcome.runs != 1 else ''}"
        print(f"  Result:   {Fore.WHITE}{runs_str}{Style.RESET_ALL}")
    print(f"  {Fore.LIGHTBLACK_EX}{outcome.commentary}{Style.RESET_ALL}")
    print(f"\n  {Fore.WHITE}{state.scoreboard()}{Style.RESET_ALL}")


def main():
    print(f"\n{'═'*55}")
    print(f"  🏏  CRICKET AI — LIVE GAME  🏏")
    print(f"{'═'*55}")
    print(f"  Overs: {TOTAL_OVERS}  |  Camera index: {CAMERA_INDEX}")
    print(f"  Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"\n  Loading model...")

    # ── Load resources ────────────────────────────────────────────────────────
    model, idx_to_label, norm_mean, norm_std, device = load_model_resources()
    print(f"  ✅ Model loaded  ({sum(p.numel() for p in model.parameters()):,} params)")

    bowler   = AIBowler()
    fieldsetter = FieldSetter()
    scorer   = ScoringEngine()
    gsm      = GameStateManager()
    logger   = BallLogger(TOTAL_OVERS)
    vis      = PitchMapVisualiser()
    state    = GameState(total_overs=TOTAL_OVERS)

    pose = mp_pose.Pose(
        static_image_mode=False, model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    buffer       = collections.deque(maxlen=SEQUENCE_LENGTH)
    prev_time    = time.time()

    # Pre-select first delivery
    delivery, tname = bowler.select_delivery(
        state.player_stats, state.current_over, TOTAL_OVERS, state.balls_in_over
    )
    field = fieldsetter.select_field(delivery, state.player_stats,
                                     state.current_over, TOTAL_OVERS)
    last_shot    = None
    last_outcome = None
    waiting_for_shot = True   # True = collecting frames for next shot

    print(f"\n  ✅ Game ready. Stand in front of the camera and bat!")
    print(f"  First ball: {DeliverySystem.describe(delivery)}")
    print(f"  Press Q to quit.\n")

    while cap.isOpened() and not state.is_over:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
            )

        kp = extract_keypoints(results)
        if kp is not None:
            buffer.append(kp)

        # ── When buffer full and waiting → run inference ───────────────────────
        if len(buffer) == SEQUENCE_LENGTH and waiting_for_shot:
            shot         = run_inference(model, np.array(buffer),
                                          norm_mean, norm_std, idx_to_label, device)
            outcome      = scorer.compute_outcome(shot, delivery, field)
            state        = gsm.apply_outcome(state, outcome, shot, delivery)
            logger.log_ball(state.current_over, state.balls_in_over,
                            delivery, shot, outcome)

            events = gsm.check_match_events(state)
            print_ball_result(state.total_balls, delivery, shot, outcome, state)

            for event in events:
                print(f"  {Fore.YELLOW}{event}{Style.RESET_ALL}")

            last_shot    = shot
            last_outcome = outcome
            buffer.clear()

            if not state.is_over:
                delivery, tname = bowler.select_delivery(
                    state.player_stats, state.current_over,
                    TOTAL_OVERS, state.balls_in_over
                )
                field = fieldsetter.select_field(delivery, state.player_stats,
                                                 state.current_over, TOTAL_OVERS)
                print(f"\n  Next ball: {Fore.YELLOW}{DeliverySystem.describe(delivery)}{Style.RESET_ALL}")

        # ── FPS ───────────────────────────────────────────────────────────────
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-9)
        prev_time = curr_time

        # ── Overlay HUD on camera frame ───────────────────────────────────────
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Score: {state.runs}/{state.wickets}  "
                    f"({state.over_string})",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame,
                    f"Buffer: {len(buffer)}/{SEQUENCE_LENGTH}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        cv2.putText(frame, f"Next: {DeliverySystem.describe(delivery)}",
                    (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)

        # ── Pitch map overlay (top-right corner) ──────────────────────────────
        pitch_canvas = vis.draw_field(field, last_shot, last_outcome)
        ph, pw = pitch_canvas.shape[:2]
        fh, fw = frame.shape[:2]
        frame[10:10+ph, fw-pw-10:fw-10] = pitch_canvas

        cv2.imshow("Cricket AI — Live Game", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── Match complete ─────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    print(f"\n{'═'*55}")
    print(f"  🏁  MATCH OVER")
    print(f"  Final score: {state.runs}/{state.wickets} in {state.over_string} overs")
    print(f"  Run rate:    {state.run_rate:.2f}")
    print(f"  Boundaries:  {state.player_stats.boundaries}")
    print(f"  Sixes:       {state.player_stats.sixes}")
    print(f"  Dot balls:   {state.player_stats.dot_balls}")
    print(f"{'═'*55}")

    logger.finalise(state.runs, state.wickets)


if __name__ == "__main__":
    main()
```

Run the full game:

```bash
python -m phase4_game.game_runner
```

---

## 16. Scoring Logic Deep Dive

Understanding exactly how a ball result is computed helps you tune the game to feel realistic.

### Full computation chain for one ball

```
Player plays cover_drive against outswing_off delivery

1. classify_difficulty("cover_drive", outswing_off)
   → line=OUTSIDE_OFF, length=GOOD_LENGTH
   → "natural" (correct shot for this delivery)

2. base_probs = BASE_PROBS[(cover_drive, "natural")]
   → {"6": 0.02, "4": 0.35, "3": 0.02, "2": 0.08, "1": 0.20, "0": 0.18, "W": 0.15}

3. shot_direction = 135° (cover region) + gauss(0, 12) ≈ 128°

4. field.get_fielder_at_angle(128°, tolerance=28°)
   → cover fielder at 135°, radius=0.70 (mid-range)
   → Not a catching position

5. Field modifier (mid-range outfield fielder):
   probs["4"] *= 0.15   → 4s dramatically reduced
   probs["6"] *= 0.3    → 6s reduced
   probs["1"] += probs["4"] * 0.7  → converted to singles

6. Outswing modifier:
   probs["W"] *= 1.3   → edge to slip risk higher

7. Renormalise all probs

8. Sample: result = "1"  (single run — cover fielder cut off the 4)

9. Commentary: "Cover drive — worked for a single, fielder cut it off."
```

### Tuning the feel of the game

Adjust these values in `scoring.py` to change how the game plays:

| Parameter | Effect of increasing |
|---|---|
| `probs["W"]` in "wrong" table | More wickets for wrong shots |
| `fielder tolerance_deg` | Fielders cover wider zones (fewer gaps) |
| `probs["4"]` in "natural" table | More boundaries for good shots |
| Catching modifier `* 2.2` | Slip catches more frequent |
| Outswing modifier `* 1.3` | Swing bowling deadlier |

---

## 17. Troubleshooting

### `ModuleNotFoundError: No module named 'phase4_game'`

Always run from the project root:

```bash
cd cricket-ai
python -m phase4_game.game_runner
```

### Game reads shots too frequently / too slowly

The game processes a shot every time the 30-frame buffer fills. At 30 fps this takes ~1 second. If your camera runs at lower FPS, shots will be processed less often. Check FPS in the window and if needed reduce buffer size:

```python
SEQUENCE_LENGTH = 20   # faster response, slightly less accurate
```

### Wickets falling on every ball

Your scoring matrix weights are unbalanced. Open `scoring.py` and reduce the `wW` parameter in `_probs()` calls — the last argument. Start with halving all wicket weights.

### Field visualiser not showing in correct corner

Ensure your camera resolution is at least 1280×720. On lower resolutions the pitch map may not fit. Reduce `PitchMapVisualiser.SIZE` to 300.

### `colorama` not found

```bash
pip install colorama
```

### Shots not being detected (always "uncertain")

Your confidence threshold may be too high for your current model accuracy. Lower it temporarily:

```python
CONFIDENCE_THRESHOLD = 0.45
```

If uncertainty persists, the issue is with the Phase 3 model — go back and check test accuracy.

---

## 18. Phase 4 Checklist

- [ ] `entities.py` imports without error — all dataclasses defined
- [ ] `delivery.py` — `DeliverySystem.from_template("good_length_off")` returns a Delivery
- [ ] `field.py` — `FieldSetter().load_preset("attacking_off_side")` returns 10 positions
- [ ] `scoring.py` — `ScoringEngine().compute_outcome(...)` returns a BallOutcome
- [ ] `bowler.py` — `AIBowler().select_delivery(PlayerStats(), 0, 10, 0)` returns a delivery
- [ ] `game_state.py` — `GameStateManager().apply_outcome(...)` updates score correctly
- [ ] `logger.py` — SQLite file created in `data/game_logs/`
- [ ] `pitch_map.py` — field visualiser test shows fielders on a circle
- [ ] Full game runner (`game_runner.py`) starts without error
- [ ] Webcam shows live skeleton + score HUD + pitch map overlay
- [ ] Terminal prints ball result after each shot
- [ ] Commentary varies — not the same text every ball
- [ ] Wickets are realistic — not every ball
- [ ] SQLite log file grows with each ball played
- [ ] Game ends correctly after TOTAL_OVERS overs or 10 wickets
- [ ] Final scoreboard prints to terminal
- [ ] `requirements.txt` updated with `colorama` and `tabulate`

---

## 19. What Comes Next — Phase 5 Preview

In Phase 5 you will build the **live web dashboard** — a React frontend and FastAPI backend that move the game out of the terminal and into a browser UI with:

- Live camera feed embedded in the page
- Real-time score card updating via WebSocket
- Interactive SVG pitch map showing every ball's shot direction
- Ball-by-ball commentary feed scrolling in real time
- Delivery announcement panel showing what the AI is about to bowl
- Shot detection confidence meter
- Match summary charts (run rate graph, wagon wheel)

The backend will be a FastAPI server that wraps the game engine you built in Phase 4, exposing it via WebSocket so the React frontend can receive updates instantly after every ball.

---

*Cricket AI Project — Phase 4 Guide*  
*Built as part of a real-time cricket batting analysis system*
