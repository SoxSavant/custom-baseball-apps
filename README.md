# SoxSavant — Custom Baseball Analytics Apps

Interactive Streamlit applications for creating customizable MLB leaderboards, player comparisons, and much more.

🌐 **Website:** [soxsavant.com](https://soxsavant.com)

## Overview
This repository includes each of the interactive analytics tools on SoxSavant. There were originally seperate apps for hitters and pitchers, but the apps were combined into `c_` files with built-in **Hitting / Pitching toggles**—allowing users to switch between player types within a single app. The original apps have been kept for continuity purposes. Many apps include both a **Graphic** and **Database** mode, allowing one to create a visual showing the top 10 players, or sift through all the players that qualify.

## Featured Applications
* **Custom Leaderboards (`c_leaderboard.py`):** Filter players in one stat by year, position, team, etc.
* **Player Comparisons (`c_comparison.py`):** Compare 2-5 players in statistics from all main baseball websites across any years
* **Savant-Style Stat Pages (`c_savantpage.py`):** Create a custom Baseball Savant style graphic for any player with even non-Statcast stats
* **Year-over-Year & Career Trends (`c_playeryoy.py`, `c_leagueyoy.py`):** Track individual player changes and league-wide player changes year-over-year
* **Streak & Season Finders (`statcorrelation.py`, `stattrajectory.py`, `c_streakfinder.py`):** Analyze leaguewide statistical correlations, career arcs, and year over year stat streaks

## Tech Stack
* **Frontend / App Framework:** Python, Streamlit
* **Data Processing & Visualization:** Pandas, NumPy, Matplotlib / Plotly
* **Data Pipeline:** Automated daily updates pulled from AWS S3 (processed with AWS Lambda & EventBridge)
