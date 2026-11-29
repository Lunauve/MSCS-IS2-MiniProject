# 01. Problem Identification

## Proposed Project Title

Detecting Sungka Setup Errors from Overhead Photos Using a Convolutional Neural Network

## Description of the Problem

Before a game of sungka begins, each of the 14 small pits should contain seven shells. A player who loses count during setup may know that all the shells are on the board and still be unsure whether each pit has the right number. Placing one shell in the wrong pit leaves one pit with six and another with eight. The total stays the same.

## Project Rationale and Significance

The starting count determines how many shells a player picks up on the first move. For someone resuming setup after an interruption, identifying the pit with an extra shell and the pit missing one would show exactly where to move the shell before play. The project tests whether a single overhead photo gives enough information to locate both pits, even when shells touch or overlap.

## General and Specific Objectives

### General Objective

Develop and evaluate a photo-based checker that identifies one-shell setup errors on one sungka board photographed from a fixed overhead position.

### Specific Objectives

1. Train a model to classify each small pit in a board photo as containing six, seven, or eight shells. Exclude the two end stores from the check.
2. Mark each pit that needs attention and tell the player whether to add or remove one shell.
3. Compare the model with a baseline that counts visible shell shapes on fresh board setups verified by hand. Measure per-pit accuracy, how often the checker gives both correct adjustments without flagging another pit, and how often it flags a correctly set board.

## Scope and Limitations

The checker is designed around one specific error: **a single shell moved from one small pit to another** on an otherwise correct board. It is not a general diagnosis tool for every possible incorrect configuration.

- The model knows only three classes: six, seven and eight. A pit holding five, nine or any other count is outside what it can recognize, and it will still be assigned one of the three classes.
- The checker suggests a correction only when the predictions match the supported case: every pit is seven, or exactly one pit is six and exactly one pit is eight. Any other pattern, such as two pits at six or a six with no matching eight, is reported as "outside the supported case, please recount by hand" instead of a guessed fix.
- The end stores, game positions during play and errors that involve more than one shell are excluded.
- Results apply to one board and one set of shells photographed from a fixed overhead position.
