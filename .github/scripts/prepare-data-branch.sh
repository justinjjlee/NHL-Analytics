#!/usr/bin/env bash
set -euo pipefail

git config --local user.name 'github-actions[bot]'
git config --local user.email 'github-actions[bot]@users.noreply.github.com'
git fetch origin main

branch_ref=$(git ls-remote --heads origin refs/heads/automation/data)
if [ -n "$branch_ref" ]; then
  git fetch origin refs/heads/automation/data:refs/remotes/origin/automation/data
  git checkout -b automation/data refs/remotes/origin/automation/data
  git merge --no-edit origin/main
else
  git checkout -b automation/data origin/main
fi
