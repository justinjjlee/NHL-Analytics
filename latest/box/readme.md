# Box Score and Game Summary Data
This directory stores game-level box scores, betting odds, and processed game summaries. While updates are primarily handled by the GitHub Action daily schedule, you can manually trigger an ad-hoc pull.

### Automated publishing

The odds, game and player collectors share the `automation/data` branch and one data-update pull request to `main`. Runs are queued so each starts with the previous run's unmerged data, including odds API state. A run merges current `main` into the data branch; a conflict fails the run and requires manual resolution. Updates reach `main` and its consumers only after the pull request is merged. A delayed or failed run can miss a closing-line snapshot; an unmerged PR delays its availability on `main`.

Data-only pushes to `main` do not start collectors; scheduled and manual runs remain available. Checkout uses a read-only token, and the App token is created only for publishing.

An administrator must configure the following before the workflows can publish:

1. Install a GitHub App on this repository with **Contents: read and write** and **Pull requests: read and write** permissions. In the `data-collection` environment (or repository settings), set the `DATA_COLLECTION_APP_ID` variable and `DATA_COLLECTION_APP_PRIVATE_KEY` secret. The App token lets PR updates trigger checks, unlike the default Actions token.
2. Adjust the active ruleset, which currently covers all branches and restricts updates, to permit this App to create and update `automation/data` without allowing it to bypass `main` protections. For example, exclude only `automation/data` from that ruleset and apply appropriate separate protections to the automation branch. A permitted actor must still merge the PR if `main` restricts updates.
3. Ensure CodeQL runs on pull requests and supplies the results required by the `main` ruleset. Verify the App can open PRs and that the required checks complete before merging.

The branch is created on the first run with changes; an existing open PR is updated. Merging may be manual and the workflow does not change repository rules or auto-merge. The action stores only the latest pre-game snapshot per game, not every observed price.

### Ad-hoc Data Pull Instructions
To manually update the data in this directory, run the following scripts from the repository root using the `uv` environment:

1. **Pull Game Box Scores:**
   ```bash
   uv run python src/data/apinhle/data_pull_box.py
   ```

2. **Pull Game Betting Odds:**
   ```bash
   uv run python src/data/apinhle/data_pull_box_odds.py
   ```

3. **Process Game Summaries:**
   ```bash
   uv run python src/data/apinhle/data_proc_gameSummary.py
   ```
