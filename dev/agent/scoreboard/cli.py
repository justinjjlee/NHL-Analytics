"""
cli.py — Command-Line Interface for the Scoreboard Agent Framework.

Usage:
    python dev/agent/scoreboard/cli.py --latest
    python dev/agent/scoreboard/cli.py --date 2026-10-13
    python dev/agent/scoreboard/cli.py --game-id 2026020090
"""
import argparse
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Tuple

# Add current directory and repo root to Python path
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

repo_root = current_dir.parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    from dev.agent.scoreboard.agent import ScoreboardAgent
except (ImportError, ValueError):
    from agent import ScoreboardAgent


DEFAULT_HF_SPACE_REPO = "jjerlee/rinklytics"


def resolve_hf_space_target(env: Optional[dict] = None) -> Tuple[Optional[str], Optional[str]]:
    """Resolve the target Hugging Face Space repo ID and wake URL from HF_SPACE_REPO.

    - Unset `HF_SPACE_REPO` defaults to `jjerlee/rinklytics`.
    - Explicitly empty `HF_SPACE_REPO` (e.g. fork CI without a Space) returns `(None, None)`.
    """
    source = os.environ if env is None else env
    raw_repo = source.get("HF_SPACE_REPO")
    space_repo = DEFAULT_HF_SPACE_REPO if raw_repo is None else raw_repo.strip()
    if not space_repo:
        return None, None
    slug = re.sub(r"[^a-z0-9-]+", "-", space_repo.lower().replace("/", "-")).strip("-")
    if not slug:
        return space_repo, None
    return space_repo, f"https://{slug}.hf.space"


def main():
    parser = argparse.ArgumentParser(
        description="NHL Scoreboard Agent — Automated game recaps, player standouts, and slate analytics."
    )
    parser.add_argument("--date", type=str, default=None, help="Slate date to analyze (YYYY-MM-DD).")
    parser.add_argument("--latest", action="store_true", help="Automatically analyze the most recent completed slate.")
    parser.add_argument("--backfill-days", type=int, default=None, help="Retroactively upgrade all algorithmic-guardrail slates/games in the past N days (e.g., 30) to LLM recaps.")
    parser.add_argument("--game-id", type=int, default=None, help="Analyze a specific single game ID (e.g., 2026020090).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save generated markdown recaps.")
    parser.add_argument("--no-save", action="store_true", help="Do not write markdown reports to disk.")
    parser.add_argument("--print-recap", action="store_true", help="Print the generated narrative directly to stdout.")
    parser.add_argument("--llm-prompt", action="store_true", help="Generate and print an LLM synthesis prompt.")
    parser.add_argument("--record-hf", action="store_true", help="Record and sync recaps directly to Hugging Face dataset (jjerlee/nhl-analytics).")
    parser.add_argument("--mode", type=str, choices=["auto", "lm-studio", "local-llm", "llm", "router-llm", "algorithmic"], default="auto", help="Narrative generator mode: 'lm-studio' (Local LM Studio at http://127.0.0.1:1234), 'router-llm' (Meta-Llama-3.2-3B via router), 'algorithmic' (deterministic guardrails), or 'auto' (LM Studio with fallback).")
    parser.add_argument("--lm-studio-url", type=str, default="http://127.0.0.1:1234/v1", help="Base URL for local LM Studio API (default: http://127.0.0.1:1234/v1).")
    parser.add_argument("--lm-model", type=str, default=None, help="Explicit model ID in LM Studio (default: auto-detect from /v1/models).")
    parser.add_argument("--all-games-llm", action="store_true", help="Generate full LLM narratives for every individual game on the slate (default: generates executive slate review with LLM and individual game recaps with Algorithmic Engine for fast batch performance).")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="Hugging Face model ID for router LLM generation.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose debug logging.")

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    agent = ScoreboardAgent(
        output_dir=args.output_dir,
        model_mode=args.mode,
        lm_studio_url=args.lm_studio_url,
        lm_model_id=args.lm_model,
        llm_model_id=args.model_id,
    )

    # 1. Single Game Analysis
    if args.game_id:
        print(f"\n🏒 Running Scoreboard Agent for Game ID: {args.game_id}...")
        game = agent.analyze_game(args.game_id, save_report=not args.no_save)
        print(f"\n✅ Analysis Complete: {game.headline}")
        print(f"Final Score: {game.away_team.team_abbrev} {game.away_team.score} @ {game.home_team.team_abbrev} {game.home_team.score} ({game.period_type})")
        print("\nThree Stars:")
        for s in game.three_stars:
            print(f"  ⭐ {s.star}. {s.name} ({s.team_abbrev} - {s.position}): {s.stat_summary}")

        if game.notables:
            print("\nKey Notables:")
            for n in game.notables:
                print(f"  🔥 [{n.category.upper()}] {n.title} -> {n.description}")

        if args.print_recap:
            print("\n" + "=" * 70)
            print(agent.narrator.generate_single_game_markdown(game))
            print("=" * 70)
        return

    # 1b. Retroactive Backfill for Past N Days of Algorithmic Guardrail Recaps
    if args.backfill_days and args.backfill_days > 0:
        try:
            from dev.agent.scoreboard.dataset_store import HFScoreboardStore, get_model_priority
            from dev.agent.scoreboard.env_utils import is_local_streamlit
        except ImportError:
            from dataset_store import HFScoreboardStore, get_model_priority
            from env_utils import is_local_streamlit

        if is_local_streamlit() and args.mode != "algorithmic":
            is_healthy, detected_model, err = agent.narrator.check_lm_studio_health()
            if not is_healthy:
                print(
                    f"\n⚠️ LM Studio is offline ({err}). Start LM Studio at {agent.narrator.lm_studio_url} "
                    "and load a model before running --backfill-days so past guardrail recaps are upgraded with an LLM."
                )
                return
            print(f"\n🤖 Connected to LM Studio ({detected_model}) for {args.backfill_days}-day LLM backfill.")

        store = HFScoreboardStore()
        store._load_tables(refresh_remote=True)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=args.backfill_days)).strftime("%Y-%m-%d")

        pending_dates = []
        if store._slate_recaps_df is not None and not store._slate_recaps_df.empty:
            for d in sorted(store._slate_recaps_df["game_date"].astype(str).unique(), reverse=True):
                if d < cutoff:
                    continue
                slate_ok = store.is_slate_llm_generated(d)
                games = store.get_games_for_date(d)
                games_ok = bool(games) and all(get_model_priority(g.get("generator_model")) >= 2 for g in games)
                if not slate_ok or not games_ok:
                    pending_dates.append(d)

        if not pending_dates:
            print(f"\n✅ All recorded slates and games in the past {args.backfill_days} days (>= {cutoff}) already have Tier-2 LLM recaps!")
            return

        print(f"\n🔄 Found {len(pending_dates)} date(s) in the past {args.backfill_days} days needing LLM upgrade: {', '.join(pending_dates)}")
        game_mode = "algorithmic" if args.mode == "algorithmic" else None
        upgraded = 0
        for d in pending_dates:
            store._load_tables(refresh_remote=True)
            slate_already_llm = store.is_slate_llm_generated(d)
            existing_games = store.get_games_for_date(d)
            already_llm_ids = {
                int(g["game_id"])
                for g in existing_games
                if g.get("game_id") is not None and get_model_priority(g.get("generator_model")) >= 2
            }
            print(f"\n🏒 Backfilling {d} (skipping {len(already_llm_ids)}/{len(existing_games)} already-LLM games, slate_ok={slate_already_llm})...")
            slate = agent.analyze_slate(
                d,
                save_report=not args.no_save,
                game_narrative_mode=game_mode,
                skip_llm_game_ids=already_llm_ids,
                skip_slate_llm=slate_already_llm,
            )
            if not slate or not slate.games:
                print(f"   ⚠️ No games analyzed for {d}, skipping.")
                continue

            slate_model = getattr(slate, "generator_model", "algorithmic-guardrails-v1")
            target_games = [g for g in slate.games if int(g.game_id) not in already_llm_ids]
            game_models = [getattr(g, "generator_model", "algorithmic-guardrails-v1") for g in (target_games or slate.games)]
            best_game_model = max(game_models, key=get_model_priority) if game_models else slate_model
            slate_is_tier2 = (not slate_already_llm) and get_model_priority(slate_model) >= 2
            games_is_tier2 = bool(target_games) and get_model_priority(best_game_model) >= 2

            if not slate_is_tier2 and not games_is_tier2:
                print(f"   ⚠️ {d} fell back to {best_game_model}; preserving existing records without committing.")
                continue

            if args.record_hf:
                store._load_tables(refresh_remote=True)
                if slate_is_tier2:
                    store.record_slate(slate, generator_model=slate_model, force=True)
                if games_is_tier2:
                    store.record_games(target_games, generator_model=best_game_model, force=False)
                print(f"   ✅ Upgraded & synced {d} (slate={slate_model}, best_game={best_game_model}).")
                upgraded += 1
            else:
                print(f"   ✅ Analyzed {d} (slate={slate_model}, best_game={best_game_model}; pass --record-hf to sync).")
                upgraded += 1

        print(f"\n🏁 Backfill complete: upgraded {upgraded}/{len(pending_dates)} date(s).")
        return

    # 2. Slate-wide Analysis
    target_date = args.date
    if args.latest or not target_date:
        target_date = agent.get_latest_date()

    print(f"\n🏒 Running Scoreboard Agent for Slate Date: {target_date}...")
    game_mode = "algorithmic" if args.mode == "algorithmic" else None
    slate = agent.analyze_slate(target_date, save_report=not args.no_save, game_narrative_mode=game_mode)

    print(f"\n✅ Slate Analysis Complete for {slate.date}:")
    print(f"   • Total Games: {slate.total_games} | Total Goals: {slate.total_goals} (Avg {slate.avg_goals_per_game:.1f})")
    print(f"   • Home Wins: {slate.home_wins} | Away Wins: {slate.away_wins} | OT/SO Games: {slate.ot_so_games}")

    if slate.slate_three_stars:
        print("\n🏆 League-Wide Three Stars of the Night:")
        for s in slate.slate_three_stars:
            print(f"   ⭐ {s.star}. {s.name} ({s.team_abbrev} - {s.position}): {s.stat_summary}")

    if slate.slate_notables:
        print(f"\n🔥 Top Milestones & Highlights ({len(slate.slate_notables)} detected):")
        for n in slate.slate_notables[:5]:
            print(f"   • {n.title} ({n.entity}): {n.description}")

    print(f"\n📁 Reports directory: {agent.output_dir}")

    if args.record_hf:
        try:
            from dev.agent.scoreboard.dataset_store import HFScoreboardStore
        except ImportError:
            from dataset_store import HFScoreboardStore
        store = HFScoreboardStore()
        print(f"\n☁️ Recording and syncing recaps directly to Hugging Face dataset ({store.repo_id})...")
        store._load_tables(refresh_remote=True)
        slate_model = getattr(slate, "generator_model", "algorithmic-guardrails-v1")
        game_model = (
            getattr(slate.games[0], "generator_model", "algorithmic-guardrails-v1")
            if slate.games
            else slate_model
        )
        store.record_slate(slate, generator_model=slate_model)
        store.record_games(slate.games, generator_model=game_model)
        print("✅ Finished recording to Hugging Face dataset store!")

        # If running in a headless CI environment that only produced Tier-1 algorithmic recaps,
        # wake/restart the Hugging Face Space so its ZeroGPU worker upgrades the date to Tier-2 LLM recaps.
        if not store.is_slate_llm_generated(target_date):
            space_repo, space_url = resolve_hf_space_target()
            if space_repo:
                try:
                    import requests
                    from huggingface_hub import HfApi
                    if store.token:
                        HfApi(token=store.token).restart_space(space_repo)
                        print(f"⚡ Triggered Hugging Face Space ({space_repo}) ZeroGPU worker to upgrade recaps to LLM.")
                    elif space_url:
                        requests.get(space_url, timeout=10)
                        print(f"⚡ Pinged Hugging Face Space ({space_url}) to wake ZeroGPU worker.")
                except Exception as e:
                    print(f"ℹ️ Note waking Hugging Face Space: {e}")


    if args.llm_prompt:
        print("\n" + "-" * 70)
        print("🤖 Generated LLM Synthesis Prompt:")
        print(agent.generate_llm_synthesis_prompt(slate))
        print("-" * 70)

    if args.print_recap:
        print("\n" + "=" * 70)
        print(agent.narrator.generate_slate_markdown(slate))
        print("=" * 70)


if __name__ == "__main__":
    main()
